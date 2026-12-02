"""
l4s_common.py - shared experimental protocol for landslide4sense.

every training script (the baseline benchmark and the novel-architecture code) imports this module,
so split, normalisation, augmentation, loss, optimiser, lr schedule, early stopping, seeds and metrics
are identical by construction. change a setting here and it changes for every model.

usage from any training script:
    from l4s_common import *
    data = prepare_data()                       # cache + block split + leakage audit + train-only norm stats
    hist = train_one('MyNet', lambda: MyNet(), data, seed=0)                  # optional: loss_fn=MyLoss()
    row  = evaluate_run('MyNet', lambda: MyNet(), data, seed=0)
"""
import os, json, math, time, glob, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

# ============================================================== 1. protocol (single source of truth)
PROTOCOL_VERSION = 'v3-2026-11-30'
PROTOCOL = dict(
    # data split (see block_split below). the patches are neighbouring map tiles, so the split is made of
    # contiguous blocks of patch ids with a 42-tile gap around every validation/test block. 42 = one full row
    # of the widest map (41) + 1, which also removes diagonal (corner) contacts.
    split_mode='block',
    n_blocks=20, gap=42, split_seed=0, split_tries=20000,
    random_fracs=(0.70, 0.15, 0.15), random_split_seed=42,                     # leaky reference split only
    # optimisation
    max_epochs=150, patience=10, min_delta=1e-4,           # early stopping on val f1 @ threshold
    batch_size=16, eval_batch_size=64,
    lr=1e-3, weight_decay=1e-4, warmup_epochs=1, grad_clip=1.0,
    plateau_factor=0.5, plateau_patience=4, min_lr=1e-6,   # reduce-on-plateau (val f1), must be < patience
    loss='bce+dice', threshold=0.5,
    seeds=(0,1,2),                                            # one run per model (seed 0); add seeds here for mean +- std
    augment='dihedral',                                    # 8 flips/rotations, per sample, train only
    in_channels=14, amp=True, channels_last=True,
)
# smoke mode (L4S_SMOKE=1): 1 epoch per run on a small subset of tiles, only to check that a script runs end to end
# before a long gpu job. results are tagged with a different protocol version, so they can never be mixed with real runs.
SMOKE = os.environ.get('L4S_SMOKE') == '1'
SMOKE_TILES = dict(train=96, val=48, test=48)
if SMOKE:
    PROTOCOL.update(max_epochs=1); PROTOCOL_VERSION += '-SMOKE'
N_TILES, CHUNK = 3799, 760
CHANNELS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12', 'slope', 'DEM']
RED, NIR, SLOPE, DEM = 3, 7, 12, 13


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================== 2. paths
def find_data_root():
    # order: env var, ../archive next to this file (local layout), ./archive, any kaggle input folder with TrainData
    here = Path(__file__).resolve().parent
    cands = [os.environ.get('TrainData'), here.parent / 'archive', here / 'archive']
    cands += sorted(Path(p).parent for p in glob.glob('/kaggle/input/**/TrainData', recursive=True))
    for c in cands:
        if c and (Path(c) / 'TrainData' / 'img').exists():
            return Path(c)
    return None


def default_dirs():
    here = Path(__file__).resolve().parent
    writable = Path('/kaggle/working') if Path('/kaggle/working').exists() else here
    cache = Path(os.environ.get('L4S_CACHE', here / 'cache' if (here / 'cache' / 'X_0.npy').exists() else writable / 'cache'))
    out = Path(os.environ.get('L4S_OUT', writable / 'runs_v2'))
    cache.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    return cache, out


# ============================================================== 3. data cache
def build_cache(data_root, cache_dir):
    # packs TrainData into float16 chunks (N,14,128,128) + uint8 masks; original h5 files opened read-only
    import h5py
    for c in range(math.ceil(N_TILES / CHUNK)):
        if (cache_dir / f'X_{c}.npy').exists() and (cache_dir / f'Y_{c}.npy').exists():
            continue
        ids = range(c * CHUNK + 1, min((c + 1) * CHUNK, N_TILES) + 1)
        X = np.empty((len(ids), 14, 128, 128), np.float16); Y = np.empty((len(ids), 128, 128), np.uint8)
        for j, i in enumerate(ids):
            with h5py.File(Path(data_root) / 'TrainData' / 'img' / f'image_{i}.h5', 'r') as f:
                X[j] = np.nan_to_num(f['img'][()]).transpose(2, 0, 1).astype(np.float16)
            with h5py.File(Path(data_root) / 'TrainData' / 'mask' / f'mask_{i}.h5', 'r') as f:
                Y[j] = f['mask'][()]
        np.save(cache_dir / f'X_{c}.npy', X); np.save(cache_dir / f'Y_{c}.npy', Y)
        print(f'packed chunk {c}: {len(ids)} tiles')


def load_cache(cache_dir):
    n_chunks = math.ceil(N_TILES / CHUNK)
    if not all((cache_dir / f'X_{c}.npy').exists() for c in range(n_chunks)):
        root = find_data_root()
        assert root is not None, 'cache missing and raw dataset not found: set L4S_DATA_ROOT to the folder containing TrainData'
        build_cache(root, cache_dir)
    X = np.empty((N_TILES, 14, 128, 128), np.float16); Y = np.empty((N_TILES, 128, 128), np.uint8)
    for c in range(n_chunks):            # fill in place: peak memory ~1.8 gb
        X[c * CHUNK:(c + 1) * CHUNK] = np.load(cache_dir / f'X_{c}.npy')
        Y[c * CHUNK:(c + 1) * CHUNK] = np.load(cache_dir / f'Y_{c}.npy')
    return X, Y


# ============================================================== 4. splits + leakage audit
def block_split(Y, protocol=PROTOCOL):
    """spatially blocked, prevalence-matched split (0-based index arrays).

    in plain words:
      1. cut the 3,799 patch ids into 20 contiguous blocks of ~190 patches (neighbouring tiles stay together).
      2. split the 20 blocks into three thirds of the map. from every third, pick one block for validation and
         one for test, so both sets see every region.
      3. among many random picks, keep the one whose validation and test landslide share is closest to the
         training share (so f1 is not distorted by having more or fewer landslides). this only looks at mask
         statistics, never at a model, so it is the same kind of choice as a stratified split.
      4. throw away the 42 patches just before and after every validation/test block. those are the tiles
         that would touch a training tile (one row above/below, plus the diagonal corner).
    """
    n = len(Y); nb, gap = protocol['n_blocks'], protocol['gap']
    blocks = np.array_split(np.arange(n), nb)
    thirds = np.array_split(np.arange(nb), 3)
    share = np.array([Y[b].mean() for b in blocks])                       # landslide pixel share per block
    rng, best = np.random.default_rng(protocol['split_seed']), None
    for _ in range(protocol['split_tries']):
        pick = [rng.choice(t, 2, replace=False) for t in thirds]
        val, test = sorted(p[0] for p in pick), sorted(p[1] for p in pick)
        ev = sorted(val + test)
        if any(b - a < 2 for a, b in zip(ev, ev[1:])):                     # keep evaluation blocks apart
            continue
        train_share = (share.sum() - share[ev].sum()) / (nb - len(ev))
        cost = abs(share[val].mean() - train_share) + abs(share[test].mean() - train_share)
        if best is None or cost < best[0]:
            best = (cost, val, test)
    _, val, test = best
    label = np.zeros(n, int)                                               # 0 train, 1 val, 2 test, -1 gap
    for b in val: label[blocks[b]] = 1
    for b in test: label[blocks[b]] = 2
    for b in val + test:                                                   # carve the gaps out of train only
        s0, e0 = blocks[b][0], blocks[b][-1]
        before, after = slice(max(0, s0 - gap), s0), slice(e0 + 1, e0 + 1 + gap)
        label[before][label[before] == 0] = -1
        label[after][label[after] == 0] = -1
    return dict(train=np.where(label == 0)[0], val=np.where(label == 1)[0], test=np.where(label == 2)[0])


def random_split(Y, protocol=PROTOCOL):
    # the original (leaky) stratified random split, kept only to measure how much it inflates scores
    pos_frac = Y.reshape(len(Y), -1).mean(1); rng = np.random.RandomState(protocol['random_split_seed'])
    strata = np.zeros(len(Y), int); pos = pos_frac > 0
    strata[pos] = 1 + np.digitize(pos_frac[pos], np.quantile(pos_frac[pos], [0.25, 0.5, 0.75]))
    out = dict(train=[], val=[], test=[]); fr = protocol['random_fracs']
    for s in np.unique(strata):
        idx = rng.permutation(np.where(strata == s)[0])
        a, b = int(round(fr[0] * len(idx))), int(round(fr[1] * len(idx)))
        out['train'] += idx[:a].tolist(); out['val'] += idx[a:a + b].tolist(); out['test'] += idx[a + b:].tolist()
    return {k: np.array(sorted(v)) for k, v in out.items()}


def get_split(mode, Y, protocol=PROTOCOL):
    return block_split(Y, protocol) if mode == 'block' else random_split(Y, protocol)


def neighbour_graph(X, cache_dir=None, thr=0.35):
    """recovers which tiles touch, from the pixels alone (no layout assumption).
    tiles a, b are horizontal neighbours if a's right edge and b's left edge are each other's best match among
    all 3,799 tiles and the match score is < thr (vertical: bottom/top edges). score = mean over 14 channels and
    128 edge pixels of |difference| / channel std. on this data the known 41-wide map is recovered with
    100% best-match accuracy; links come out at id offsets 1 (horizontal), 41 (main map), 11/15/26 (the three
    smaller scenes at the end). diagonal (corner) neighbours are derived from the horizontal + vertical links."""
    fp = Path(cache_dir) / 'neighbours.json' if cache_dir else None
    if fp and fp.exists():
        g = json.load(open(fp)); return {k: [tuple(x) for x in v] for k, v in g.items()}
    sd = torch.tensor([X[::20, c].astype(np.float32).std() for c in range(14)]).view(1, 14, 1)
    def edges(side):
        out = []
        for k in range(0, len(X), 400):
            t = torch.from_numpy(X[k:k + 400]).float()
            e = {'r': t[..., :, -1], 'l': t[..., :, 0], 'b': t[..., -1, :], 't': t[..., 0, :]}[side]
            out.append((e / sd).flatten(1))
        return torch.cat(out)
    g = {}
    for kind, (sa, sb) in dict(h=('r', 'l'), v=('b', 't')).items():
        A, B = edges(sa), edges(sb)
        S = torch.cdist(A, B, p=1) / A.shape[1]; S.fill_diagonal_(1e9)
        best_ab, best_ba, sc = S.argmin(1), S.argmin(0), S.min(1).values
        ok = (best_ba[best_ab] == torch.arange(len(X))) & (sc < thr)
        g[kind] = [(int(a), int(best_ab[a])) for a in torch.nonzero(ok)[:, 0]]   # 0-based (left/top, right/bottom)
    right = dict(g['h']); left = {b: a for a, b in g['h']}; below = dict(g['v'])
    diag = set()
    for a in range(len(X)):
        for c in (below.get(right.get(a, -1)), right.get(below.get(a, -1), -1)):     # down-right corner
            if c is not None and c >= 0: diag.add((a, c))
        for c in (below.get(left.get(a, -1)), left.get(below.get(a, -1), -1)):       # down-left corner
            if c is not None and c >= 0: diag.add((a, c))
    g['d'] = sorted(diag)
    if fp: json.dump(g, open(fp, 'w'))
    return g


def leakage_audit(X, split, graph, verbose=True):
    # counts neighbour links (shared edge or shared corner) between tiles in different splits
    lab = np.full(len(X), '', object)
    for k, v in split.items(): lab[v] = k
    res = {}
    for kind, nm in [('h', 'edge (left-right)'), ('v', 'edge (top-bottom)'), ('d', 'corner')]:
        cross = [(a + 1, b + 1) for a, b in graph[kind] if lab[a] and lab[b] and lab[a] != lab[b]]
        res[kind] = len(cross)
        if verbose:
            print(f'  cross-split {nm:18s} contacts: {len(cross):5d}' + (f'  e.g. ids {cross[:3]}' if cross else ''))
    res['total'] = sum(res.values())
    return res


# ============================================================== 5. normalisation + batching
def norm_stats(X, idx):
    # per-channel mean/std from the train split only (float64 accumulation)
    s, ss = np.zeros(14), np.zeros(14)
    for k in range(0, len(idx), 256):
        b = X[idx[k:k + 256]].astype(np.float64); s += b.sum((0, 2, 3)); ss += (b ** 2).sum((0, 2, 3))
    n = len(idx) * 128 * 128; m = s / n
    return m, np.sqrt(ss / n - m ** 2)


class TileData:
    # holds all tiles (float16) on the gpu when it fits, otherwise on the cpu; yields normalised batches
    def __init__(self, X, Y, split, mean, std, device):
        self.split, self.device = split, device
        on_gpu = device.type == 'cuda' and torch.cuda.mem_get_info()[0] > 6e9
        self.store = torch.device('cuda') if on_gpu else torch.device('cpu')
        self.X = torch.from_numpy(X).to(self.store); self.Y = torch.from_numpy(Y).to(self.store)
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 14, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 14, 1, 1)

    def batch(self, idx):
        ii = torch.as_tensor(np.asarray(idx), device=self.store)
        x = self.X[ii].to(self.device, non_blocking=True).float(); y = self.Y[ii].to(self.device, non_blocking=True).float()
        return (x - self.mean) / self.std, y.unsqueeze(1)

    def iterate(self, part, batch_size, shuffle=False, epoch=0, seed=0, augment=False):
        idx = self.split[part]
        rng = np.random.default_rng(seed * 100003 + epoch)            # data order depends on (seed, epoch) only
        order = rng.permutation(idx) if shuffle else idx
        for s in range(0, len(order), batch_size):
            x, y = self.batch(order[s:s + batch_size])
            if augment:
                x, y = dihedral(x, y, rng)
            yield x, y


def dihedral(x, y, rng):
    # per-sample random rot90 (k=0..3) + optional horizontal flip, applied identically to image and mask
    k = rng.integers(0, 4, len(x)); f = rng.integers(0, 2, len(x))
    xo, yo = torch.empty_like(x), torch.empty_like(y)
    for kk in range(4):
        for ff in range(2):
            m = np.where((k == kk) & (f == ff))[0]
            if len(m) == 0: continue
            mi = torch.as_tensor(m, device=x.device)
            xs, ys = torch.rot90(x[mi], kk, (2, 3)), torch.rot90(y[mi], kk, (2, 3))
            if ff: xs, ys = xs.flip(3), ys.flip(3)
            xo[mi], yo[mi] = xs, ys
    return xo, yo


def prepare_data(split_mode=None, protocol=PROTOCOL, device=None, audit=True, X=None, Y=None):
    # one call that every training script uses: cache, split, leakage audit, train-only normalisation.
    # pass X, Y to reuse arrays already in memory (e.g. when preparing both split modes)
    split_mode = split_mode or protocol['split_mode']
    device = device or pick_device()
    cache, out = default_dirs()
    if X is None or Y is None:
        X, Y = load_cache(cache)
    split = get_split(split_mode, Y, protocol)
    assert not (set(split['train']) & set(split['val']) or set(split['train']) & set(split['test']) or set(split['val']) & set(split['test']))
    pos = Y.reshape(len(Y), -1).mean(1)
    print(f'[{split_mode}] split sizes:', {k: len(v) for k, v in split.items()})
    for k, v in split.items():
        print(f'  {k:5s} landslide pixels {pos[v].mean():.4f} | patches with landslide {np.mean(pos[v] > 0):.3f}')
    audit_res = None
    if audit:
        graph = neighbour_graph(X, cache)
        print(f'  neighbour graph: {len(graph["h"])} horizontal, {len(graph["v"])} vertical, {len(graph["d"])} corner links')
        audit_res = leakage_audit(X, split, graph)
        if split_mode == 'block':
            assert audit_res['total'] == 0, 'leakage: a val/test tile touches a tile from another split'
    if SMOKE:                                                         # smoke mode: a small, evenly spread subset, so a check takes seconds
        split = {k: v[::max(1, len(v) // SMOKE_TILES[k])][:SMOKE_TILES[k]] for k, v in split.items()}
        print('  SMOKE: subset sizes', {k: len(v) for k, v in split.items()})
    mean, std = norm_stats(X, split['train'])
    td = TileData(X, Y, split, mean, std, device)
    print(f'  tiles stored on {td.store}; norm stats from {len(split["train"])} train tiles')
    return dict(X=X, Y=Y, split=split, split_mode=split_mode, mean=mean, std=std, td=td, device=device, out=out, audit=audit_res)


# ============================================================== 6. loss + metrics
def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits); inter = (p * y).sum()
    return 1 - (2 * inter + eps) / (p.sum() + y.sum() + eps)


def criterion(logits, y):
    return F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)


# rtp segmentation loss: shared so that the benchmark's SmallUNet+RTPLoss and rtp-net use identical code and settings
RTP_SEG_LOSS = dict(pos_weight=5.0,      # landslide pixels count 5x in the weighted bce (they are only ~2.3% of pixels)
                    lovasz_weight=0.5)   # weight of the lovasz term, which optimises iou directly


def lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if len(gt_sorted) > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_hinge(logits, labels):
    """binary lovasz hinge (berman et al. 2018), computed per image and averaged."""
    losses = []
    for lg, lb in zip(logits.flatten(1), labels.flatten(1)):
        signs = 2.0 * lb - 1.0
        errors = 1.0 - lg * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(F.relu(errors_sorted), lovasz_grad(lb[perm])))
    return torch.stack(losses).mean()


class SegLoss(torch.nn.Module):
    """weighted bce + lovasz hinge, always computed in fp32. it is a module with a registered buffer, so it moves
    to the gpu together with the model (train_one does this)."""
    def __init__(self, pos_weight=RTP_SEG_LOSS['pos_weight'], lovasz_weight=RTP_SEG_LOSS['lovasz_weight']):
        super().__init__()
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))
        self.lovasz_weight = lovasz_weight

    def forward(self, out, y):
        logits = (out['logits'] if isinstance(out, dict) else out).float()
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight)
        return bce + self.lovasz_weight * lovasz_hinge(logits, y)


def tversky_loss(logits, y, alpha=0.4, beta=0.6, eps=1.0):
    # tversky index = tp / (tp + alpha*fp + beta*fn); alpha = beta = 0.5 is dice, beta > alpha punishes missed landslides more
    p = torch.sigmoid(logits); tp = (p * y).sum(); fp = (p * (1 - y)).sum(); fn = ((1 - p) * y).sum()
    return 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)


class MixLoss(torch.nn.Module):
    """configurable segmentation loss for the loss screen in the benchmark: (weighted) bce plus any of dice /
    lovasz / tversky, in fp32. MixLoss(1, dice=1) is the standard bce + dice."""
    def __init__(self, pos_weight=1.0, dice=0.0, lovasz=0.0, tversky=0.0, alpha=0.4, beta=0.6):
        super().__init__()
        self.register_buffer('pos_weight', torch.tensor([float(pos_weight)]))
        self.dice, self.lovasz, self.tversky, self.alpha, self.beta = dice, lovasz, tversky, alpha, beta

    def forward(self, out, y):
        z = logits_of(out).float()
        loss = F.binary_cross_entropy_with_logits(z, y, pos_weight=self.pos_weight)
        if self.dice: loss = loss + self.dice * dice_loss(z, y)
        if self.lovasz: loss = loss + self.lovasz * lovasz_hinge(z, y)
        if self.tversky: loss = loss + self.tversky * tversky_loss(z, y, self.alpha, self.beta)
        return loss


def confusion(prob, y, thr):
    pred = np.asarray(prob) >= thr; y = np.asarray(y).astype(bool)
    return dict(tp=int((pred & y).sum()), fp=int((pred & ~y).sum()), fn=int((~pred & y).sum()), tn=int((~pred & ~y).sum()))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), (tp / (tp + fp + fn) if tp + fp + fn else 0.0)


def scores(c):
    """f1 / iou / precision / recall are for the LANDSLIDE class only (what the landslide4sense competition reports).
    the macro_* numbers and miou average the landslide class and the background class (each computed from the same
    pixel-pooled confusion matrix; for background, the roles are swapped: its tp is tn, its fp is fn, its fn is fp)."""
    tp, fp, fn, tn = c['tp'], c['fp'], c['fn'], c['tn']
    p, r, f1, iou = prf(tp, fp, fn); pb, rb, f1b, iou_b = prf(tn, fn, fp)
    return dict(f1=f1, iou=iou, precision=p, recall=r, accuracy=(tp + tn) / max(1, tp + fp + fn + tn),
                macro_f1=(f1 + f1b) / 2, macro_precision=(p + pb) / 2, macro_recall=(r + rb) / 2, miou=(iou + iou_b) / 2)


THRS = np.round(np.arange(0.05, 0.951, 0.05), 2)
SIZE_BINS = [(0, 50, '<50 px'), (50, 200, '50-200 px'), (200, 1000, '200-1000 px'), (1000, 1e9, '>1000 px')]


def tune_threshold(prob, y):
    f1 = [scores(confusion(prob, y, t))['f1'] for t in THRS]
    return float(THRS[int(np.argmax(f1))])


def object_recall(prob, y, thr, frac=0.5):
    # share of ground-truth landslide objects (8-connected) with >= frac of their pixels detected, by size
    from skimage.measure import label as cc_label
    hit = {b[2]: [0, 0] for b in SIZE_BINS}
    for p, m in zip(prob, y):
        if not m.any(): continue
        lab = cc_label(m, connectivity=2); areas = np.bincount(lab.ravel())
        cov = np.bincount(lab.ravel(), weights=(p >= thr).ravel().astype(float), minlength=len(areas))
        for k in range(1, len(areas)):
            for lo, hi, bn in SIZE_BINS:
                if lo <= areas[k] < hi:
                    hit[bn][1] += 1; hit[bn][0] += int(cov[k] / areas[k] >= frac)
    return {f'objrec {k}': (v[0] / v[1] if v[1] else float('nan')) for k, v in hit.items()}


# ============================================================== 7. training engine (identical for every model)
DEVICE_ANNOUNCED = False


def cuda_help():
    import shutil
    has_driver = shutil.which('nvidia-smi') is not None
    return (f'no usable NVIDIA GPU for PyTorch (torch {torch.__version__}, built for CUDA {torch.version.cuda}, '
            f'torch.cuda.is_available() = {torch.cuda.is_available()}, nvidia-smi {"found" if has_driver else "not found"}).\n'
            + ('  nvidia-smi works, so PyTorch is most likely the CPU-only build (the default `pip install torch` on Windows).\n'
               '  Reinstall a CUDA build: pick "Pip" + your CUDA version at https://pytorch.org/get-started/locally and run that command,\n'
               '  then check:  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"\n'
               if has_driver else
               '  no NVIDIA driver was found: install the driver for your GPU first (or use Colab / Kaggle with a GPU runtime).\n')
            + '  To run on the CPU / Apple GPU anyway (very slow), set L4S_ALLOW_CPU=1.')


def pick_device():
    """cuda > apple mps > cpu. choose explicitly with L4S_DEVICE=cuda | cuda:1 | mps | cpu.
    a real run refuses to start on cpu / mps unless L4S_ALLOW_CPU=1 (smoke mode is always allowed), so a missing
    or CPU-only PyTorch install fails immediately with instructions instead of silently training for days."""
    global DEVICE_ANNOUNCED
    want = os.environ.get('L4S_DEVICE', '').strip().lower()
    mps_ok = getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()
    if want:
        if want.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('L4S_DEVICE=' + want + ' but ' + cuda_help())
        dev = torch.device(want)
    elif torch.cuda.is_available():
        dev = torch.device('cuda')
    elif mps_ok:
        dev = torch.device('mps')                                    # apple silicon (m1/m2/m3)
    else:
        dev = torch.device('cpu')
    if dev.type != 'cuda' and not (SMOKE or os.environ.get('L4S_ALLOW_CPU') == '1'):
        raise RuntimeError(f'refusing to start a full run on {dev}: ' + cuda_help())
    if dev.type == 'cuda':
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())

        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True                        # faster convs (fixed input size); tiny run-to-run nondeterminism
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        if not DEVICE_ANNOUNCED:
            p = torch.cuda.get_device_properties(dev)
            print(f'GPU: {p.name} | compute capability {p.major}.{p.minor} | {p.total_memory / 2 ** 30:.1f} GiB | '
                  f'torch {torch.__version__} / CUDA {torch.version.cuda} | mixed precision: {amp_dtype(dev)}')
    elif not DEVICE_ANNOUNCED:
        print(f'WARNING: running on {dev}, not an NVIDIA GPU - this will be very slow')
    DEVICE_ANNOUNCED = True
    return dev


def amp_dtype(device):
    # mixed precision only on nvidia gpus: bf16 on ampere or newer, otherwise fp16 (with a grad scaler)
    if device.type == 'cuda':
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def use_amp(device, protocol=PROTOCOL):
    return protocol['amp'] and device.type == 'cuda'


def use_channels_last(device, protocol=PROTOCOL):
    return protocol['channels_last'] and device.type == 'cuda'


def prep_model(model, device, protocol=PROTOCOL):
    model = model.to(device)
    return model.to(memory_format=torch.channels_last) if use_channels_last(device, protocol) else model


def autocast(device, protocol=PROTOCOL):
    # mixed-precision context on nvidia gpus, a no-op everywhere else
    import contextlib
    if use_amp(device, protocol):
        return torch.autocast('cuda', dtype=amp_dtype(device))
    return contextlib.nullcontext()


def logits_of(out):
    # models may return a plain logit tensor or a dict with extra outputs (e.g. rtp-net); we only need the logits
    return out['logits'] if isinstance(out, dict) else out


@torch.no_grad()
def predict(model, data, part, protocol=PROTOCOL):
    # sigmoid probabilities (n,128,128) float32 + targets uint8 + mean loss (standard loss, for logging only)
    model.eval(); dev = data['device']; probs, ys, tot, n = [], [], 0.0, 0
    for x, y in data['td'].iterate(part, protocol['eval_batch_size']):
        if use_channels_last(dev, protocol): x = x.contiguous(memory_format=torch.channels_last)
        with autocast(dev, protocol):
            logits = logits_of(model(x))
        logits = logits.float(); tot += criterion(logits, y).item() * len(x); n += len(x)
        probs.append(torch.sigmoid(logits)[:, 0].cpu()); ys.append(y[:, 0].to(torch.uint8).cpu())
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), tot / n


def run_dir(data, name, seed):
    d = data['out'] / data['split_mode'] / name.replace('/', '_') / f'seed{seed}'
    d.mkdir(parents=True, exist_ok=True); return d


def loss_signature(loss_fn):
    # a text that changes whenever the loss changes (class, every scalar setting, every buffer value)
    if loss_fn is None:
        return 'standard bce+dice'
    if not isinstance(loss_fn, torch.nn.Module):
        return getattr(loss_fn, '__name__', repr(loss_fn))
    parts = []
    for n, m in loss_fn.named_modules():
        scal = {k: v for k, v in vars(m).items() if isinstance(v, (bool, int, float, str, tuple)) and not k.startswith('_') and k != 'training'}
        bufs = {k: [round(x, 6) for x in v.flatten().tolist()] for k, v in m._buffers.items() if v is not None}
        parts.append(f'{n or "loss"}:{type(m).__name__}{sorted(scal.items())}{sorted(bufs.items())}')
    return ' | '.join(parts)


def run_fingerprint(model, loss_fn):
    # identifies what a run was trained with: model structure (layer types, parameter names and shapes) and loss.
    # layer types, not repr(), so a library upgrade does not change it. it cannot see a change inside a forward()
    # function that leaves layers and shapes alone: for that, use a new run name.
    import hashlib
    h = hashlib.sha1()
    for n, m in model.named_modules():
        h.update(f'{n}:{type(m).__name__}'.encode())
    for k, v in model.state_dict().items():
        h.update(f'{k}{tuple(v.shape)}'.encode())
    return dict(params=sum(p.numel() for p in model.parameters()), arch_hash=h.hexdigest()[:12], loss=loss_signature(loss_fn))


def check_fingerprint(old, new, rd):
    # runs are skipped / resumed by name, so refuse when the model or loss behind the name has changed
    if not old:
        print(f'  note: {rd.parent.name}/{rd.name} has no fingerprint (run from before the check existed); assuming it is unchanged')
    elif old != new:
        raise RuntimeError(f'{rd}: this run was trained with a different model or loss than the one now defined under the same name.\n'
                           f'  saved:   {old}\n  current: {new}\n'
                           f'  use a new model name, or delete that run folder to retrain it.')


def train_one(name, build_fn, data, seed, loss_fn=None, protocol=PROTOCOL, log=print):
    """trains one (model, split, seed) run under the shared protocol; resumable; returns the history dict.

    loss_fn: leave as None for the standard loss (bce + dice on the logits). a method that needs its own loss
    (e.g. rtp-net) passes a module/function called as loss_fn(model_output, y); the model is then called with
    return_details=True so the loss can see auxiliary outputs. everything else (split, optimiser, schedule,
    early stopping, clipping, seeds, metrics) stays identical for every model.
    """
    rd = run_dir(data, name, seed); hp, bp, lp = rd / 'history.json', rd / 'best.pt', rd / 'last.pt'
    fp = run_fingerprint(build_fn(), loss_fn)                             # what this name means right now (model structure + loss)
    if hp.exists():
        h = json.load(open(hp))
        check_fingerprint(h.get('fingerprint'), fp, rd)                   # same name must mean the same model and loss
        if h.get('completed') and bp.exists():
            assert h['protocol_version'] == PROTOCOL_VERSION, f'{rd} was trained under protocol {h["protocol_version"]}'
            log(f'[{data["split_mode"]}/{name}/s{seed}] already trained ({len(h["epochs"])} epochs) - skipping'); return h
    dev = data['device']; tag = f'[{data["split_mode"]}/{name}/s{seed}]'
    seed_everything(seed)                                                 # init + data order depend on seed only
    model = prep_model(build_fn(), dev, protocol)
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn = loss_fn.to(dev)                                         # its buffers (e.g. pos_weight) must sit on the same device
    opt = torch.optim.AdamW(model.parameters(), lr=protocol['lr'], weight_decay=protocol['weight_decay'])
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=protocol['plateau_factor'],
                                                         patience=protocol['plateau_patience'], min_lr=protocol['min_lr'])
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp(dev, protocol) and amp_dtype(dev) == torch.float16)
    steps = math.ceil(len(data['split']['train']) / protocol['batch_size']); warm = protocol['warmup_epochs'] * steps
    hist = dict(model=name, split=data['split_mode'], seed=seed, protocol_version=PROTOCOL_VERSION, protocol=protocol,
                params_M=sum(p.numel() for p in model.parameters()) / 1e6, device=str(dev),
                amp_dtype=str(amp_dtype(dev)) if use_amp(dev, protocol) else 'float32',
                loss='standard bce+dice' if loss_fn is None else type(loss_fn).__name__, fingerprint=fp, epochs=[], completed=False)
    start, best, since_best, step = 0, -1.0, 0, 0
    if lp.exists():                                                       # resume after a disconnect
        ck = torch.load(lp, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); plateau.load_state_dict(ck['plateau'])
        scaler.load_state_dict(ck['scaler']); hist, start, best, since_best, step = ck['hist'], ck['epoch'] + 1, ck['best'], ck['since_best'], ck['step']
        log(f'{tag} resuming at epoch {start + 1}')
    for ep in range(start, protocol['max_epochs']):
        model.train(); t0 = time.time(); tl, n = 0.0, 0; terms_sum = {}
        for x, y in data['td'].iterate('train', protocol['batch_size'], shuffle=True, epoch=ep, seed=seed,
                                       augment=protocol['augment'] == 'dihedral'):
            if step < warm:                                               # linear warm-up, per iteration
                for g in opt.param_groups: g['lr'] = protocol['lr'] * (step + 1) / warm
            if use_channels_last(dev, protocol): x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with autocast(dev, protocol):
                out = model(x) if loss_fn is None else model(x, return_details=True)
            loss = criterion(logits_of(out).float(), y) if loss_fn is None else loss_fn(out, y)   # losses always in fp32
            for k, v in (getattr(loss_fn, 'last_terms', None) or {}).items():          # optional per-term values (detached tensors)
                terms_sum[k] = terms_sum.get(k, 0.0) + v * len(x)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                                          # clip the real (unscaled) gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), protocol['grad_clip'])
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(x); n += len(x); step += 1
        if dev.type == 'cuda': torch.cuda.synchronize()
        t_train = time.time() - t0
        pv, yv, vl = predict(model, data, 'val', protocol); s = scores(confusion(pv, yv, protocol['threshold']))
        if ep + 1 >= protocol['warmup_epochs']:
            plateau.step(s['f1'])
        improved = s['f1'] > best + protocol['min_delta']
        if improved:
            best, since_best = s['f1'], 0
            torch.save(dict(model=model.state_dict(), epoch=ep + 1, val_f1=best, name=name, seed=seed), bp)
        else:
            since_best += 1
        rec = dict(epoch=ep + 1, train_loss=tl / n, val_loss=vl, **{f'train_loss_{k}': float(v) / n for k, v in terms_sum.items()},
                   **{f'val_{k}': v for k, v in s.items()},
                   lr=opt.param_groups[0]['lr'], train_time_s=t_train, epoch_time_s=time.time() - t0)
        hist['epochs'].append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), plateau=plateau.state_dict(), scaler=scaler.state_dict(),
                        hist=hist, epoch=ep, best=best, since_best=since_best, step=step), lp)
        json.dump(hist, open(hp, 'w'), indent=1)
        log(f'{tag} ep {ep + 1:3d} train {rec["train_loss"]:.4f} val {vl:.4f} '
            f'F1 {s["f1"]:.4f} IoU {s["iou"]:.4f} lr {rec["lr"]:.1e} {rec["epoch_time_s"]:.0f}s' + ('  *' if improved else ''))
        if since_best >= protocol['patience']:
            log(f'  early stop: no val F1 gain > {protocol["min_delta"]} for {protocol["patience"]} epochs'); break
    hist.update(completed=True, best_val_f1=best, best_epoch=int(np.argmax([e['val_f1'] for e in hist['epochs']]) + 1),
                epochs_run=len(hist['epochs']), stopped_early=len(hist['epochs']) < protocol['max_epochs'],
                train_time_min=sum(e['epoch_time_s'] for e in hist['epochs']) / 60)
    json.dump(hist, open(hp, 'w'), indent=1)
    return hist


def load_best(name, build_fn, data, seed):
    m = prep_model(build_fn(), data['device'])
    ck = torch.load(run_dir(data, name, seed) / 'best.pt', map_location=data['device'], weights_only=False)
    m.load_state_dict(ck['model']); return m.eval(), ck


def evaluate_run(name, build_fn, data, seed, protocol=PROTOCOL):
    """best-val checkpoint -> test metrics @0.5 and @val-tuned threshold, average precision, object recall,
    empty-patch false-positive rate. the threshold is chosen on validation only; test is touched once."""
    from sklearn.metrics import average_precision_score
    rp = run_dir(data, name, seed) / 'test_metrics.json'
    if rp.exists():
        row = json.load(open(rp))
        if 'test_macro_f1' in row or not (run_dir(data, name, seed) / 'best.pt').exists():
            return row
        # saved before macro metrics existed: re-evaluate the saved best checkpoint (inference only, no retraining)
        print(f'  re-evaluating {name}/seed{seed} from its saved checkpoint to add macro metrics')
        os.replace(rp, rp.with_name('test_metrics_before_macro.json'))
    hist = json.load(open(run_dir(data, name, seed) / 'history.json'))
    old = hist.get('fingerprint')
    model, ck = load_best(name, build_fn, data, seed)
    if old and old['params'] != sum(p.numel() for p in model.parameters()):
        raise RuntimeError(f'{name}/seed{seed}: saved run has {old["params"]} parameters, the model now defined has a different size')
    pv, yv, _ = predict(model, data, 'val', protocol); t_opt = tune_threshold(pv, yv)
    t0 = time.time(); pt, yt, _ = predict(model, data, 'test', protocol); t_inf = time.time() - t0
    s05, sopt = scores(confusion(pt, yt, protocol['threshold'])), scores(confusion(pt, yt, t_opt))
    empty = ~yt.reshape(len(yt), -1).any(1)
    row = dict(model=name, split=data['split_mode'], seed=seed, params_M=hist['params_M'], best_epoch=ck['epoch'],
               epochs_run=hist['epochs_run'], train_time_min=hist['train_time_min'], val_f1=ck['val_f1'],
               device=hist.get('device'), amp_dtype=hist.get('amp_dtype'), eval_device=str(data['device']),   # hardware the run was trained on
               **{f'test_{k}': v for k, v in s05.items()}, thr_val_opt=t_opt, **{f'test_{k}@valthr': v for k, v in sopt.items()},
               test_ap=float(average_precision_score(yt.ravel(), pt.ravel())),
               empty_patch_fp_rate=float((pt[empty] >= protocol['threshold']).reshape(empty.sum(), -1).any(1).mean()),
               infer_tiles_per_s=len(yt) / t_inf, **object_recall(pt.astype(np.float32), yt, protocol['threshold']))
    json.dump(row, open(rp, 'w'), indent=1)
    return row


# ============================================================== 8. aggregation over seeds
def hardware_report(df):
    # prints which device / precision each model was trained with, and warns when compared runs differ:
    # cpu-fp32 and gpu-bf16 runs of the same model can differ by more than the gap between two models.
    if 'device' not in df or df['device'].isna().all():
        print('hardware: not recorded for these runs'); return
    d = df.assign(hw=df['device'].fillna('unknown').astype(str) + ' / ' + df['amp_dtype'].fillna('unknown').astype(str))
    for hw, g in d.groupby('hw'):
        print(f'  trained on {hw}: {sorted(g.model.unique())}')
    if d.hw.nunique() > 1:
        print('  WARNING: the runs above were trained on different hardware or precision - do not read small F1 gaps between them as real')


def summarise(df, metric='test_f1'):
    # mean, std, min, max over seeds. overlapping min-max ranges do not show two models are equivalent, so the only
    # label is which model has the highest mean; judge the rest from mean, std and the per-seed numbers
    import pandas as pd
    rows = []
    for (split, model), g in df.groupby(['split', 'model']):
        v = g[metric].values
        rows.append(dict(split=split, model=model, n_seeds=len(v), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0,
                         min=v.min(), max=v.max()))
    s = pd.DataFrame(rows).sort_values(['split', 'mean'], ascending=[True, False]).reset_index(drop=True)
    s['rank_group'] = ''
    for split, g in s.groupby('split'):
        s.loc[g.index[0], 'rank_group'] = 'highest mean'
    return s

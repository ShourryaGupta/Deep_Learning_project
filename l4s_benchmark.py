# %% [markdown]
# # Landslide4Sense - baseline benchmark v2
#
# Fixes three problems with v1: (1) a leaky random split, (2) under-training with a single seed,
# (3) no non-deep-learning reference points.
#
# - **Split**: spatially blocked, prevalence-matched split shared with the RTP-Net code: 20 contiguous id blocks,
#   validation and test each take one block from every third of the map (train 2,155 / val 570 / test 570
#   patches, ~2.3-2.4% landslide pixels in every set), with 42-tile gaps. A neighbour graph recovered from the
#   pixels confirms that no val/test tile shares an edge or corner with a tile from another split. The old
#   random split is retrained under the same protocol so the inflation can be measured.
# - **Training**: GPU, early stopping (patience 10 on val F1, cap 150 epochs), gradient clipping 1.0, 3 seeds per model; results
#   reported as mean ± std and min-max. Models whose ranges overlap the best one are called tied.
# - **Reference points**: B0 all-zero, B1 NDVI + slope rule, B2 per-pixel random forest.
#
# Every protocol setting lives in `l4s_common.PROTOCOL`, which the novel-architecture code also imports.
#
# Run in VS Code (the `# %%` markers make each block a cell), or as `python l4s_benchmark.py`.
# Re-running is safe: finished runs are skipped and interrupted runs resume from their last epoch.

# %% [markdown]
# ## 1. Setup

# %%
import os, json, math, time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from l4s_common import *

import sys
if 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')                                   # plain `python` run: save figures, don't open windows
try:
    display
except NameError:
    display = print

# what to run (override with env vars, e.g. L4S_SPLITS=block L4S_MODELS=UNet)
SPLITS = [s for s in os.environ.get('L4S_SPLITS', 'block,random').split(',') if s]     # block first: the result that matters
DL_MODELS = [m for m in os.environ.get('L4S_MODELS', 'UNet,AttentionUNet,ResUNet-R34,UNet++-R34').split(',') if m]
SEEDS = [int(s) for s in os.environ.get('L4S_SEEDS', ','.join(map(str, PROTOCOL['seeds']))).split(',')]
RUN_CLASSICAL = os.environ.get('L4S_CLASSICAL', '1') == '1'

DEVICE = pick_device()                                     # cuda > apple mps > cpu
torch.backends.cudnn.benchmark = True                      # faster convs; tiny run-to-run nondeterminism, covered by seeds
CACHE_DIR, OUT_DIR = default_dirs()
FIG_DIR = OUT_DIR / 'figures'; FIG_DIR.mkdir(parents=True, exist_ok=True)

# validation prints
print('protocol', PROTOCOL_VERSION); print(json.dumps(PROTOCOL, indent=1))
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else '', '| mixed precision:', use_amp(DEVICE))
print('splits:', SPLITS, '| models:', DL_MODELS, '| seeds:', SEEDS, '| classical baselines:', RUN_CLASSICAL)
print('cache:', CACHE_DIR, '| outputs:', OUT_DIR)
if DEVICE.type == 'cpu':
    print('WARNING: no GPU found - training to convergence on CPU will take days')

# %% [markdown]
# ## 2. Model zoo
#
# All models take 14 channels and return one full-resolution logit map. Trained from scratch
# (`encoder_weights=None`). Only the first four are in the default run; the rest stay selectable via `L4S_MODELS`.

# %%
import segmentation_models_pytorch as smp


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    # additive attention gate (oktay et al. 2018): g = decoder gating signal, x = encoder skip
    def __init__(self, cg, cx, cint):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(cg, cint, 1, bias=False), nn.BatchNorm2d(cint))
        self.wx = nn.Sequential(nn.Conv2d(cx, cint, 1, bias=False), nn.BatchNorm2d(cint))
        self.psi = nn.Sequential(nn.Conv2d(cint, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))


class UNet(nn.Module):
    # classic 4-level u-net, base width 32; attention=True inserts attention gates on every skip
    def __init__(self, in_ch=14, n_cls=1, base=32, attention=False):
        super().__init__()
        w = [base * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([ConvBlock(in_ch, w[0])] + [ConvBlock(w[i], w[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([ConvBlock(2 * w[i], w[i]) for i in reversed(range(4))])
        self.gates = nn.ModuleList([AttentionGate(w[i], w[i], max(w[i] // 2, 8)) for i in reversed(range(4))]) if attention else None
        self.head = nn.Conv2d(w[0], n_cls, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        x = skips.pop()
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x); s = skips.pop()
            if self.gates is not None:
                s = self.gates[j](x, s)
            x = dec(torch.cat([x, s], 1))
        return self.head(x)


def _smp(arch, encoder):
    return lambda: getattr(smp, arch)(encoder_name=encoder, encoder_weights=None, in_channels=PROTOCOL['in_channels'], classes=1)


MODEL_ZOO = {
    'UNet':           lambda: UNet(PROTOCOL['in_channels'], 1, 32, attention=False),
    'AttentionUNet':  lambda: UNet(PROTOCOL['in_channels'], 1, 32, attention=True),
    'ResUNet-R34':    _smp('Unet', 'resnet34'),
    'UNet++-R34':     _smp('UnetPlusPlus', 'resnet34'),
    'DeepLabV3+-R34': _smp('DeepLabV3Plus', 'resnet34'),
    'FPN-R34':        _smp('FPN', 'resnet34'),
    'PSPNet-R34':     _smp('PSPNet', 'resnet34'),
    'MANet-R34':      _smp('MAnet', 'resnet34'),
    'SegFormer-B0':   _smp('Segformer', 'mit_b0'),
}

# validation prints: shapes and sizes of the models that will run
with torch.no_grad():
    for name in DL_MODELS:
        m = MODEL_ZOO[name]().eval(); out = m(torch.randn(1, 14, 128, 128))
        assert out.shape == (1, 1, 128, 128), name
        print(f'{name:15s} out {tuple(out.shape)} params {sum(p.numel() for p in m.parameters()) / 1e6:6.2f}M')
del m, out

# %% [markdown]
# ## 3. Data, splits and leakage audit
#
# `prepare_data` builds or loads the packed cache, makes the split, and recovers the tile-neighbour graph
# from the pixels (edges that are each other's best match across all 14 channels). It then counts edge and
# corner contacts that cross splits, and refuses to continue if the block split has any. Normalisation
# statistics come from the train split only.

# %%
X_ALL, Y_ALL = load_cache(CACHE_DIR)
DATA = {mode: prepare_data(mode, device=DEVICE, X=X_ALL, Y=Y_ALL) for mode in SPLITS}

# validation prints
for mode, d in DATA.items():
    print(f'{mode:6s} sizes', {k: len(v) for k, v in d['split'].items()}, '| cross-split contacts:', d['audit'])
if 'block' in DATA:
    assert DATA['block']['audit']['total'] == 0

# %% [markdown]
# ## 4. Classical reference points (no deep learning)
#
# - **B0 all-zero**: predicts "no landslide" everywhere. High pixel accuracy, zero F1, which is why F1 is the metric.
# - **B1 NDVI + slope rule**: landslide if NDVI < t1 and slope >= t2. Both thresholds are picked by exhaustive
#   search on the validation pixels (64 x 64 quantile grid), then applied unchanged to test. The released bands
#   are rescaled per band, so this NDVI is a monotonic transform of the true NDVI; a tuned threshold rule is
#   therefore equivalent. The slope channel is also rescaled, which is likewise harmless to a tuned threshold.
#   If slope does not help, the search can switch the slope condition off (t2 = minimum).
# - **B2 per-pixel random forest**: 14 bands + NDVI per pixel, no neighbourhood. Trained on a class-balanced
#   sample of 300k train pixels, probability threshold tuned on val, 3 seeds.
#
# All are evaluated with exactly the same metric code as the networks.

# %%
from sklearn.ensemble import RandomForestClassifier


def ndvi(x):                                     # x: (..., 14, h, w) float32
    return (x[:, NIR] - x[:, RED]) / (x[:, NIR] + x[:, RED] + 1e-6)


def test_row(name, split_mode, seed, prob_or_pred, y, thr, extra):
    s = scores(confusion(prob_or_pred, y, thr))
    empty = ~y.reshape(len(y), -1).any(1)
    return dict(model=name, split=split_mode, seed=seed, kind='classical', **{f'test_{k}': v for k, v in s.items()},
                empty_patch_fp_rate=float((np.asarray(prob_or_pred)[empty] >= thr).reshape(empty.sum(), -1).any(1).mean()),
                **object_recall(np.asarray(prob_or_pred, np.float32), y, thr), **extra)


def run_b0(d):
    yt = d['Y'][d['split']['test']]; yv = d['Y'][d['split']['val']]
    z = np.zeros(yt.shape, np.float32)
    return [test_row('B0 all-zero', d['split_mode'], 0, z, yt, 0.5,
                     dict(val_f1=scores(confusion(np.zeros(yv.shape), yv, 0.5))['f1'], params_M=0.0))]


def rule_features(d, part):
    x = d['X'][d['split'][part]]
    nd = np.concatenate([ndvi(x[k:k + 128].astype(np.float32)) for k in range(0, len(x), 128)])
    return nd, x[:, SLOPE].astype(np.float32), d['Y'][d['split'][part]]


def run_b1(d, nb=64):
    nd, sl, y = rule_features(d, 'val')
    rng = np.random.default_rng(0); sub = rng.choice(nd.size, min(nd.size, 2_000_000), replace=False)
    q_nd = np.unique(np.quantile(nd.ravel()[sub], np.linspace(0, 1, nb + 1)[1:-1]))
    q_sl = np.unique(np.quantile(sl.ravel()[sub], np.linspace(0, 1, nb + 1)[1:-1]))
    bn, bs = np.digitize(nd.ravel(), q_nd), np.digitize(sl.ravel(), q_sl)          # bins 0..len(q)
    na, nbs = len(q_nd) + 1, len(q_sl) + 1
    hp = np.bincount(bn * nbs + bs, weights=y.ravel(), minlength=na * nbs).reshape(na, nbs)
    hn = np.bincount(bn * nbs + bs, weights=1 - y.ravel(), minlength=na * nbs).reshape(na, nbs)
    def counts(h):   # c[i, j] = pixels with ndvi bin < i and slope bin >= j
        a = np.vstack([np.zeros((1, nbs)), np.cumsum(h, 0)])
        return np.hstack([np.cumsum(a[:, ::-1], 1)[:, ::-1], np.zeros((na + 1, 1))])
    tp, fp = counts(hp), counts(hn); fn = y.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i, j = np.unravel_index(np.argmax(f1), f1.shape)
    t_nd = q_nd[i - 1] if 1 <= i <= len(q_nd) else (np.inf if i > len(q_nd) else -np.inf)
    t_sl = q_sl[j - 1] if j >= 1 and j <= len(q_sl) else (-np.inf if j == 0 else np.inf)
    ndt, slt, yt = rule_features(d, 'test')
    pred = ((ndt < t_nd) & (slt >= t_sl)).astype(np.float32)
    # direction sanity check on train pixels (does steep / low-ndvi actually mark landslides here?)
    tr = d['split']['train'][::5]                                       # every 5th train tile is enough for means
    xr = d['X'][tr].astype(np.float32); ndr, slr, yr = ndvi(xr), xr[:, SLOPE], d['Y'][tr]; del xr
    print(f'  [B1] train means landslide vs background: ndvi {ndr[yr == 1].mean():.3f} vs {ndr[yr == 0].mean():.3f} | '
          f'slope {slr[yr == 1].mean():.3f} vs {slr[yr == 0].mean():.3f}')
    print(f'  [B1] tuned on val: ndvi < {t_nd:.4f}, slope >= {t_sl:.4f} (val F1 {f1[i, j]:.4f})')
    return [test_row('B1 NDVI+slope rule', d['split_mode'], 0, pred, yt, 0.5,
                     dict(val_f1=float(f1[i, j]), params_M=0.0, thr_ndvi=float(t_nd), thr_slope=float(t_sl)))]


def pixel_feats(x):                              # (n,14,h,w) float16 -> (n*h*w, 15) float32
    x = x.astype(np.float32)
    return np.concatenate([x, ndvi(x)[:, None]], 1).transpose(0, 2, 3, 1).reshape(-1, 15)


def rf_predict(clf, d, part, chunk=32):
    idx = d['split'][part]; out = np.empty((len(idx), 128, 128), np.float16)
    for k in range(0, len(idx), chunk):
        p = clf.predict_proba(pixel_feats(d['X'][idx[k:k + chunk]]))[:, 1]
        out[k:k + chunk] = p.reshape(-1, 128, 128)
    return out


def run_b2(d, seed, n_per_class=150_000):
    rng = np.random.default_rng(seed); tr = d['split']['train']; Ytr = d['Y'][tr]
    pos = np.argwhere(Ytr == 1); pos = pos[rng.choice(len(pos), min(n_per_class, len(pos)), replace=False)]
    neg = np.stack([rng.integers(0, len(tr), 3 * n_per_class), rng.integers(0, 128, 3 * n_per_class), rng.integers(0, 128, 3 * n_per_class)], 1)
    neg = neg[Ytr[neg[:, 0], neg[:, 1], neg[:, 2]] == 0][:n_per_class]
    coords = np.vstack([pos, neg]); lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    x = d['X'][tr[coords[:, 0]], :, coords[:, 1], coords[:, 2]].astype(np.float32)          # (n,14)
    feats = np.concatenate([x, ((x[:, NIR] - x[:, RED]) / (x[:, NIR] + x[:, RED] + 1e-6))[:, None]], 1)
    t0 = time.time()
    clf = RandomForestClassifier(n_estimators=10 if SMOKE else 100, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(feats, lab)
    pv = rf_predict(clf, d, 'val'); yv = d['Y'][d['split']['val']]; t_opt = tune_threshold(pv, yv)
    pt = rf_predict(clf, d, 'test'); yt = d['Y'][d['split']['test']]
    print(f'  [B2 seed {seed}] {len(lab)} training pixels ({len(pos)} landslide) | val-tuned threshold {t_opt} | {time.time() - t0:.0f}s')
    return [test_row('B2 RF per-pixel', d['split_mode'], seed, pt, yt, t_opt,
                     dict(val_f1=scores(confusion(pv, yv, t_opt))['f1'], params_M=0.0, thr_val_opt=t_opt))]


CLASSICAL = []
if RUN_CLASSICAL:
    for mode, d in DATA.items():
        fp = OUT_DIR / mode / f'classical_{PROTOCOL_VERSION}.csv'          # tied to the split version
        if fp.exists():
            CLASSICAL.append(pd.read_csv(fp)); print(f'[{mode}] classical baselines loaded from {fp}'); continue
        print(f'[{mode}] classical baselines')
        rows = run_b0(d) + run_b1(d)
        for s in SEEDS:
            rows += run_b2(d, s)
        df = pd.DataFrame(rows); fp.parent.mkdir(parents=True, exist_ok=True); df.to_csv(fp, index=False); CLASSICAL.append(df)
CLASSICAL = pd.concat(CLASSICAL, ignore_index=True) if CLASSICAL else pd.DataFrame()

# validation prints
if len(CLASSICAL):
    display(CLASSICAL[['split', 'model', 'seed', 'test_f1', 'test_iou', 'test_precision', 'test_recall', 'test_accuracy']].round(4))
    print('rows:', len(CLASSICAL), '| models:', CLASSICAL.model.unique().tolist())

# %% [markdown]
# ## 5. Train the deep models (splits x models x seeds)
#
# Identical protocol for every run (see `PROTOCOL`). Each run trains until val F1 stops improving for
# 10 epochs (cap 150), keeps the best-val checkpoint, then is evaluated once on test.
# Files: `runs_v2/<split>/<model>/seed<k>/{best.pt,last.pt,history.json,test_metrics.json}`.

# %%
DL_ROWS = []
for mode in SPLITS:
    for name in DL_MODELS:
        for seed in SEEDS:
            t0 = time.time()
            hist = train_one(name, MODEL_ZOO[name], DATA[mode], seed)
            row = evaluate_run(name, MODEL_ZOO[name], DATA[mode], seed); row['kind'] = 'deep'
            DL_ROWS.append(row)
            print(f'== {mode}/{name}/seed{seed}: {hist["epochs_run"]} epochs (best {hist["best_epoch"]}) | '
                  f'val F1 {hist["best_val_f1"]:.4f} | test F1 {row["test_f1"]:.4f} IoU {row["test_iou"]:.4f} | '
                  f'{(time.time() - t0) / 60:.1f} min this session', flush=True)
DL = pd.DataFrame(DL_ROWS)
DL.to_csv(OUT_DIR / 'deep_runs.csv', index=False)

# validation prints
print('deep runs:', len(DL), '| expected:', len(SPLITS) * len(DL_MODELS) * len(SEEDS))
print('stopped early in', int(sum(json.load(open(run_dir(DATA[r.split], r.model, r.seed) / 'history.json'))['stopped_early'] for r in DL.itertuples())), 'runs')

# %% [markdown]
# ## 6. Results: mean ± std over seeds, with ties
#
# A model is **tied with the best** when its min-max range over seeds overlaps the best model's range.

# %%
ALL = pd.concat([DL, CLASSICAL], ignore_index=True)
ALL.to_csv(OUT_DIR / 'all_runs.csv', index=False)
SUMMARY = {}
for metric in ['test_f1', 'test_iou', 'test_precision', 'test_recall', 'val_f1']:   # test_ap is listed per run in all_runs.csv
    SUMMARY[metric] = summarise(ALL, metric)
tab = SUMMARY['test_f1'].rename(columns={'mean': 'F1 mean', 'std': 'F1 std', 'min': 'F1 min', 'max': 'F1 max'})
for m in ['test_iou', 'test_precision', 'test_recall', 'val_f1']:
    s = SUMMARY[m].set_index(['split', 'model'])
    tab[f'{m} mean'] = [s.loc[(a, b), 'mean'] for a, b in zip(tab.split, tab.model)]
    tab[f'{m} std'] = [s.loc[(a, b), 'std'] for a, b in zip(tab.split, tab.model)]
extra = ALL.groupby(['split', 'model']).agg(params_M=('params_M', 'first'), epochs_run=('epochs_run', 'mean'),
                                            train_time_min=('train_time_min', 'mean'), accuracy=('test_accuracy', 'mean')).reset_index()
tab = tab.merge(extra, on=['split', 'model'], how='left')
tab.to_csv(OUT_DIR / 'summary.csv', index=False)
for mode in SPLITS:
    print(f'\n### {mode} split (test set, threshold 0.5; B2 uses its val-tuned threshold)')
    display(tab[tab.split == mode].drop(columns='split').round(4))

# validation prints
print('summary rows:', len(tab), '| best per split:', tab.groupby('split').first()['model'].to_dict())

# %% [markdown]
# ## 7. How much did the random split inflate the scores?
#
# Same model, same protocol, only the split differs. Both test sets have about the same landslide share
# (2.3%), so the gap between them is the effect of leakage: in the random split, test tiles sit next to
# training tiles and often contain the other half of a landslide the model has already seen.

# %%
if {'block', 'random'} <= set(SPLITS):
    g = ALL[ALL.kind == 'deep'].groupby(['model', 'split'])['test_f1'].agg(['mean', 'std']).unstack('split')
    infl = pd.DataFrame({'random test F1': g[('mean', 'random')], 'random std': g[('std', 'random')],
                         'block test F1': g[('mean', 'block')], 'block std': g[('std', 'block')]})
    infl['inflation (random - block)'] = infl['random test F1'] - infl['block test F1']
    display(infl.round(4))
    infl.to_csv(OUT_DIR / 'random_split_inflation.csv')
    # validation prints
    print('models compared:', len(infl), '| mean inflation:', round(infl['inflation (random - block)'].mean(), 4))
else:
    print('skipped: needs both splits in SPLITS')

# %% [markdown]
# ## 8. Charts

# %%
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']     # categorical slots 1-4 (cvd-checked)
INK, MUTED, GREY, SURF = '#0b0b0b', '#52514e', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.titleweight': 'bold', 'axes.titlesize': 11})


def style(ax, axis='y'):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis=axis, alpha=0.25); ax.set_axisbelow(True)


# 8.1 test f1 per model: mean with min-max whiskers, one bar colour per split
order = tab[tab.split == SPLITS[0]].model.tolist()
fig, ax = plt.subplots(figsize=(12, 4.2)); xs = np.arange(len(order)); w = 0.8 / len(SPLITS)
for k, mode in enumerate(SPLITS):
    t = tab[tab.split == mode].set_index('model').reindex(order)
    pos = xs + (k - (len(SPLITS) - 1) / 2) * w
    ax.bar(pos, t['F1 mean'], w * 0.92, color=PAL[k], label=f'{mode} split', edgecolor=SURF, linewidth=1)
    ax.errorbar(pos, t['F1 mean'], yerr=[t['F1 mean'] - t['F1 min'], t['F1 max'] - t['F1 mean']], fmt='none', ecolor=INK, elinewidth=1, capsize=3)
    for p_, v in zip(pos, t['F1 mean']):
        ax.text(p_, v + 0.02, f'{v:.3f}', ha='center', fontsize=7.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels(order, rotation=20, ha='right'); ax.set_ylim(0, 1)
ax.set_ylabel('test F1 (mean over seeds)'); ax.set_title('Test F1 per model - whiskers show min-max over seeds')
ax.legend(frameon=False); style(ax); plt.tight_layout(); plt.savefig(FIG_DIR / 'test_f1_bars.png', dpi=130); plt.show()
print('bars:', len(order) * len(SPLITS))

# %%
# 8.2 training curves on the block split: val f1 and val loss per epoch, one line per seed
mode = 'block' if 'block' in SPLITS else SPLITS[0]
fig, axes = plt.subplots(2, len(DL_MODELS), figsize=(4 * len(DL_MODELS), 6.4), sharex=True, sharey='row', squeeze=False)
for c, name in enumerate(DL_MODELS):
    for k, seed in enumerate(SEEDS):
        e = pd.DataFrame(json.load(open(run_dir(DATA[mode], name, seed) / 'history.json'))['epochs'])
        axes[0, c].plot(e.epoch, e.val_f1, color=PAL[k], lw=1.8, label=f'seed {seed}')
        axes[1, c].plot(e.epoch, e.val_loss, color=PAL[k], lw=1.8)
        axes[1, c].plot(e.epoch, e.train_loss, color=PAL[k], lw=1, ls=':')
    axes[0, c].set_title(name); style(axes[0, c]); style(axes[1, c]); axes[1, c].set_xlabel('epoch')
axes[0, 0].set_ylabel('val F1 @0.5'); axes[1, 0].set_ylabel('loss (solid val, dotted train)'); axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f'Training curves ({mode} split)', fontweight='bold'); plt.tight_layout(); plt.savefig(FIG_DIR / 'training_curves.png', dpi=120); plt.show()
print('panels:', len(DL_MODELS), '| lines per panel:', len(SEEDS))

# %%
# 8.3 accuracy vs cost (block split): mean test f1 vs mean training time, whiskers = min-max
t = tab[(tab.split == mode) & tab.model.isin(DL_MODELS)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, col, lab in [(axes[0], 'train_time_min', 'mean training time per run (min)'), (axes[1], 'params_M', 'parameters (M)')]:
    ax.errorbar(t[col], t['F1 mean'], yerr=[t['F1 mean'] - t['F1 min'], t['F1 max'] - t['F1 mean']], fmt='o', color=PAL[0], ecolor=GREY, capsize=3, ms=7)
    for _, r in t.iterrows():
        ax.annotate(r.model, (r[col], r['F1 mean']), textcoords='offset points', xytext=(6, 4), fontsize=9, color=INK)
    ax.set_xlabel(lab); ax.margins(x=0.25, y=0.3); style(ax, 'both')
axes[0].set_ylabel('test F1'); axes[0].set_title('F1 vs training time'); axes[1].set_title('F1 vs model size')
plt.tight_layout(); plt.savefig(FIG_DIR / 'accuracy_vs_cost.png', dpi=130); plt.show()
print('points:', len(t))

# %%
# 8.4 object-level recall by landslide size (block split, mean over seeds)
oc = [c for c in ALL.columns if c.startswith('objrec ')]
o = ALL[ALL.split == mode].groupby('model')[oc].mean().reindex([m for m in order if m in ALL[ALL.split == mode].model.unique()])
fig, ax = plt.subplots(figsize=(12, 4)); xs = np.arange(len(o)); w = 0.2
for k, c in enumerate(oc):
    ax.bar(xs + (k - 1.5) * w, o[c], w * 0.92, color=PAL[k], label=c.replace('objrec ', ''), edgecolor=SURF)
ax.set_xticks(xs); ax.set_xticklabels(o.index, rotation=20, ha='right'); ax.set_ylim(0, 1)
ax.set_ylabel('objects detected (>=50% px)'); ax.set_title(f'Object-level recall by landslide size ({mode} test)')
ax.legend(frameon=False, ncol=4); style(ax); plt.tight_layout(); plt.savefig(FIG_DIR / 'object_recall.png', dpi=130); plt.show()
print('models:', len(o), '| size bins:', len(oc))

# %% [markdown]
# ## 9. Predictions vs ground truth (top-2 deep models, block test)
#
# For each of the two best deep models, the seed with the median test F1 is shown.
# Overlay colours: blue = true positive, orange = false positive, yellow = false negative.

# %%
def rgb(x):
    im = np.stack([x[3], x[2], x[1]], -1).astype(np.float32); lo, hi = np.percentile(im, 2), np.percentile(im, 98)
    return np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)


def overlay(x, gt, pr):
    im = rgb(x) * 0.65
    for m, hx in [(gt & pr, PAL[0]), (~gt & pr, PAL[1]), (gt & ~pr, PAL[3])]:
        im[m] = [int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return im


d = DATA[mode]; top2 = [m for m in tab[tab.split == mode].model if m in DL_MODELS][:2]
preds = {}
for name in top2:
    r = DL[(DL.split == mode) & (DL.model == name)].sort_values('test_f1'); seed = int(r.iloc[len(r) // 2].seed)
    model, _ = load_best(name, MODEL_ZOO[name], d, seed); preds[name] = (seed, predict(model, d, 'test')[0])
te = d['split']['test']; cov = d['Y'][te].reshape(len(te), -1).mean(1); rs = np.random.RandomState(1)
pick = [rs.choice(np.where((cov >= lo) & (cov < hi))[0]) for lo, hi in [(0.10, 1), (0.03, 0.10), (0.01, 0.03), (1e-9, 0.01)] if ((cov >= lo) & (cov < hi)).any()]
pick += [rs.choice(np.where(cov == 0)[0])]
fig, axes = plt.subplots(len(pick), 2 + len(top2), figsize=(3 * (2 + len(top2)), 3 * len(pick)), squeeze=False)
for r_, j in enumerate(pick):
    x, gt = d['X'][te[j]], d['Y'][te[j]].astype(bool)
    axes[r_, 0].imshow(rgb(x)); axes[r_, 1].imshow(gt, cmap='gray'); axes[r_, 0].set_ylabel(f'id {te[j] + 1}\n{cov[j] * 100:.1f}%', fontsize=9)
    for c, name in enumerate(top2):
        pr = preds[name][1][j] >= PROTOCOL['threshold']; axes[r_, 2 + c].imshow(overlay(x, gt, pr))
        cf = confusion(pr[None], gt[None], 0.5)
        axes[r_, 2 + c].set_xlabel(f'F1 {scores(cf)["f1"]:.2f}' if gt.any() else f'FP px {cf["fp"]}', fontsize=9)
for c, t_ in enumerate(['RGB (B4,B3,B2)', 'ground truth'] + [f'{n} (seed {preds[n][0]})' for n in top2]):
    axes[0, c].set_title(t_, fontsize=10)
for a in axes.flat: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(FIG_DIR / 'predictions.png', dpi=110); plt.show()
print('patches:', [int(te[j]) + 1 for j in pick], '| models:', top2)

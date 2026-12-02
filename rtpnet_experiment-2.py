# %% [markdown]
# # RTP-Net on Landslide4Sense (revised, spatially blocked split, same protocol as the benchmark)
#
# **RTP-Net** = Radiometry-aware, Topography-conditioned Prototype Network. Each idea is in its own block:
# a dual-view optical encoder, a terrain encoder, a fusion stage, a U-Net decoder with deep supervision heads,
# and a multi-prototype head.
#
# This file trains **RTP-Net only**. Its reference models (plain U-Nets, a parameter-matched U-Net, attention / residual
# U-Net, DeepLabV3+, SegFormer) live in `l4s_benchmark.py`, trained under the same split and rules.
#
# ## What changed in THIS revision (read me)
#
# The earlier version of this file left two things that made every RTP conclusion weak. Both are fixed here.
#
# 1. **Seeds.** The default run is now **3 seeds (0, 1, 2)** - the same seeds the benchmark uses - because the
#    seed-to-seed spread (~0.019 F1 on the old RTPNet) is about three times the gap we are trying to measure
#    (~0.006 F1). A single-seed number cannot tell a real difference from luck. With `best.pt` already saved for
#    seed 0, `train_one` skips it and only trains the two missing seeds, so this is cheap to complete.
#    The paired table in section 7 is the honest comparison: RTP vs SmallUNet on the SAME seeds.
# 2. **Two cheap, legitimate F1 gains, reported as clearly-labelled EXTRAS (section 5b), never mixed into the
#    apples-to-apples table:**
#    - **Test-time augmentation (TTA):** average the prediction over the 8 dihedral flips/rotations of each patch.
#      Free at train time, usually +0.005..0.015 F1. WARNING: to compare fairly you must also run the benchmark
#      with TTA - it helps every model. The plain (non-TTA) metrics in section 7 stay the comparison of record.
#    - **Seed ensemble:** average the probability maps of the 3 seeds. A 3-model ensemble reliably beats any single
#      member. This is why running all 3 seeds helps twice: the honest comparison AND a better final model.
#
# A loss screen is also available (opt-in variants below): the custom RTP loss (weighted BCE + Lovasz) made even a
# plain U-Net WORSE (0.702 vs 0.725), so the default RTP variants use the benchmark's standard **BCE + Dice**.
# For the rare, tiny targets here, **Tversky / Focal-Tversky** (beta > alpha punishes missed landslides more) is the
# loss most likely to help; `RTPNet-B-tversky` / `-ftversky` test it.
#
# The first 3-seed run gave (test F1 @0.5, mean +- std): SmallUNet 0.7251 +- 0.0058, RTPNet 0.7180 +- 0.0192,
# SmallUNet+RTPLoss 0.7020 +- 0.0059. The RTP loss made even a plain U-Net worse, and RTP-Net did not beat the plain U-Net.
# Choose models/seeds with `L4S_RTP_MODELS=...` and `L4S_SEEDS=0,1,2`; TTA is on by default (`L4S_TTA=0` to skip).
#
# | name | optical views merged by | fusion | head | main loss | deep sup. | attention | what it answers |
# |---|---|---|---|---|---|---|---|
# | `RTPNet` (old run) | gate, shared BN | softmax | prototype | weighted BCE + Lovasz | 0.2 | 0.1 | the first result (cannot be re-evaluated by this file) |
# | `RTPNet-B` (default) | gate, BN per view | softmax | prototype | BCE + Dice | off | off | does the architecture win with the benchmark's loss? |
# | `RTPNet-V2` (default) | concat + 1x1 | residual (independent gates) | CNN logits + gamma x prototype logits, fp32 clamped similarity | BCE + Dice | off | off | all revised parts together |
# | `RTPNet-B-tversky` / `-ftversky` | as B | | | BCE + Tversky / Focal-Tversky | off | off | does an imbalance-aware loss lift small-object recall? (opt-in) |
# | `RTPNet-B-concat` / `-resfuse` / `-reshead` | one revised part each on top of B | | | BCE + Dice | off | off | which revised part helps? (opt-in) |
# | `RTPNet-V2+deep` / `+attn` / `+both` | as V2 | | | BCE + Dice | 0.2 / off / 0.2 | off / 0.1 / 0.1 | does each auxiliary term earn its place? (opt-in) |
# | `RTPNet-A` | gate, BN per view | softmax | prototype | weighted BCE + Lovasz | 0.2 | 0.1 | the batch-norm fix alone, old loss (opt-in) |
#
# Section 7 puts all of them, plus the benchmark models, into one table.
#
# ## Known item that lives in `l4s_common.py`, not here
# Early stopping and the "best" checkpoint are chosen on **val F1 @0.5**, while we report **F1 @valthr** too. Picking
# the checkpoint on the same threshold we report would be slightly more principled; it is a change to `train_one` in
# `l4s_common.py` (shared by every model), so it is intentionally NOT done in this file alone - doing it only for
# RTP-Net would break the equal-footing comparison.
#
# ## What was wrong in the ORIGINAL notebook, and what changed
#
# 1. **Data leakage (old cells 3/11/12).** A random 90/10 split of neighbouring map tiles: ~92% of landslide
#    pixels on a tile edge continue into the next tile, so validation tiles showed the other half of landslides
#    seen in training. The "final" numbers were also computed on that same validation set, with the threshold
#    tuned on it too, so they were doubly optimistic.
# 2. **Data leakage, smaller (new pipeline, old cell 16).** The block split used a 41-tile gap. One row of the
#    map is 41 tiles, so the tile 42 positions away is the *diagonal* neighbour. A pixel-level check found
#    **10 validation/test tiles touching a training tile at a corner**. The gap is now 42, and the check
#    reports 0 edge and 0 corner contacts.
# 3. **Crash.** For `B1_UNet_RTPLoss` the loss was wrapped in a lambda, so it was never moved to the GPU.
#    Its `pos_weight` stayed on the CPU, which gave "Expected all tensors to be on the same device". Losses are
#    now proper modules, and the shared trainer moves them to the device.
# 4. **Not comparable with the benchmark.** Different epochs (40 / patience 8), LR (3e-4), schedule (cosine)
#    and split. Now split, optimiser, LR schedule, early stopping, clipping, seeds and metrics all come from
#    `l4s_common.PROTOCOL`, the same object the benchmark uses. Only the model and its own loss differ.
#    The segmentation part of RTP-Net's loss is also in `l4s_common`, so the benchmark's SmallUNet+RTPLoss
#    uses identical code.
# 5. **Smaller things.** Wrong channel names in old cell 10 (listed B8A, missed B10). The old cells imported
#    from an `rtpnet.py` that is not in the project. The model names `B0`/`B1` clashed with the classical
#    baselines B0/B1/B2, so they are renamed.
# 6. **Shared batch norm in the optical encoder (found after the first 3-seed run).** The two optical views went
#    through one Conv-BN-ReLU module, so a single batch norm kept one running mean/variance for two different
#    distributions. In training each call used its own batch statistics; at test time both views were normalised
#    with the blended running statistics, so the network saw different features than it was trained on. The conv
#    weights are still shared, but each view now has its own BN.
# 7. **Test set used for development diagnostics.** The diagnostics and the prediction figure now use the validation set.
# 8. **Misleading label.** "tied with best" (overlapping min-max over 3 seeds) is gone. The tables show mean, std, per-seed
#    numbers and a paired per-seed comparison with SmallUNet instead.
#
# Run in VS Code (`# %%` = cell) or as `python rtpnet_experiment.py`. Needs `l4s_common.py` in the same folder.
# Finished runs are skipped and interrupted runs resume.

# %% [markdown]
# ## 1. Setup

# %%
import os, sys, json, math, glob, contextlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
if 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')                       # plain `python` run: save figures instead of opening windows
import matplotlib.pyplot as plt
from l4s_common import *

try:
    display
except NameError:
    display = print

# one name per experiment. the loss, and the architecture switches of RTPNet, differ between them.
#   arch: BASE = the original design (with the batch-norm fix); V2 = the revised design (all three switches + stable head)
#   base 'rtp'      = weighted bce (landslide px x5) + lovasz   (the loss of the first 3-seed run)
#   base 'dice'     = plain bce + dice                          (the benchmark's standard loss)
#   base 'tversky'  = bce + tversky(alpha,beta)                 (beta>alpha punishes missed landslides more)
#   base 'ftversky' = bce + (1 - tversky)^gamma                 (focal tversky: focuses on the hard, rare pixels)
#   deep / attn     = weight of the deep-supervision / attention-guidance terms (0 = off)
BASE = dict(view_merge='gate', fusion='softmax', head='proto', stable_head=False)
V2 = dict(view_merge='concat', fusion='residual', head='residual', stable_head=True)
VARIANTS = {
    # --- does the architecture win with the benchmark's loss?  (default run)
    'RTPNet-B':         dict(arch=BASE, base='dice', deep=0.0, attn=0.0),    # batch-norm fix + standard loss, no auxiliary terms
    'RTPNet-V2':        dict(arch=V2,   base='dice', deep=0.0, attn=0.0),    # all revised parts together
    # --- loss screen on top of B: does an imbalance-aware loss lift small-object recall?   (opt-in)
    'RTPNet-B-tversky':  dict(arch=BASE, base='tversky',  deep=0.0, attn=0.0),
    'RTPNet-B-ftversky': dict(arch=BASE, base='ftversky', deep=0.0, attn=0.0),
    # --- one change at a time on top of B: which revised part helps?   (opt-in)
    'RTPNet-B-concat':  dict(arch=dict(BASE, view_merge='concat'), base='dice', deep=0.0, attn=0.0),
    'RTPNet-B-resfuse': dict(arch=dict(BASE, fusion='residual'), base='dice', deep=0.0, attn=0.0),
    'RTPNet-B-reshead': dict(arch=dict(BASE, head='residual', stable_head=True), base='dice', deep=0.0, attn=0.0),
    # --- auxiliary terms, added back one at a time on top of V2         (opt-in)
    'RTPNet-V2+deep':   dict(arch=V2, base='dice', deep=0.2, attn=0.0),
    'RTPNet-V2+attn':   dict(arch=V2, base='dice', deep=0.0, attn=0.1),
    'RTPNet-V2+both':   dict(arch=V2, base='dice', deep=0.2, attn=0.1),
    # --- isolates the batch-norm fix alone: same loss as the first run   (opt-in)
    'RTPNet-A':         dict(arch=BASE, base='rtp', deep=0.2, attn=0.1),
}
MODELS = [m for m in os.environ.get('L4S_RTP_MODELS', 'RTPNet-B,RTPNet-V2').split(',') if m]
assert all(m in VARIANTS for m in MODELS), f'unknown model in L4S_RTP_MODELS, choose from {list(VARIANTS)}'
SEEDS = [int(s) for s in os.environ.get('L4S_SEEDS', ','.join(map(str, PROTOCOL['seeds']))).split(',')]
SPLIT_MODE = 'block'                            # the spatially blocked split (gap 42, no detected contacts); do not change for reported results
USE_TTA = os.environ.get('L4S_TTA', '1') == '1'  # section 5b: test-time augmentation + seed ensemble (reported as extras)

# settings that belong to the rtp method itself (not to the shared protocol)
RTP_CFG = dict(
    **RTP_SEG_LOSS,        # pos_weight 5 + lovasz weight 0.5 (used by base='rtp' only), shared with the benchmark
    n_fg=3, n_bg=4,        # number of landslide / background prototypes
    tv_alpha=0.3, tv_beta=0.7, ft_gamma=1.333,   # tversky / focal-tversky settings (beta>alpha favours recall)
)                          # (deep-supervision and attention weights now live in VARIANTS)

DEVICE = pick_device()
CACHE_DIR, OUT_DIR = default_dirs()
FIG_DIR = OUT_DIR / 'figures'; FIG_DIR.mkdir(parents=True, exist_ok=True)

# channel positions in the 14-band input (B1..B12 are sentinel-2; B8A is not in this dataset)
OPTICAL = list(range(12))                       # B1-B12

# validation prints
print('protocol', PROTOCOL_VERSION, '| device:', DEVICE, '| mixed precision:', use_amp(DEVICE))
print('models:', MODELS, '| seeds:', SEEDS, '| split:', SPLIT_MODE, '| TTA/ensemble extras:', USE_TTA)
print('rtp settings:', RTP_CFG)
print('outputs:', OUT_DIR)

# %% [markdown]
# ## 2. Data: same cache, same split, same normalisation as the benchmark
#
# `prepare_data` builds or loads the packed cache and makes the shared split. It then checks, from the pixels
# alone, that no validation/test tile touches a training tile, and stops if one does. Normalisation statistics
# come from the training tiles only.

# %%
DATA = prepare_data(SPLIT_MODE, device=DEVICE)

# validation prints
print('split sizes:', {k: len(v) for k, v in DATA['split'].items()})
print('cross-split contacts:', DATA['audit'])
assert DATA['audit']['total'] == 0

# %% [markdown]
# ## 3. RTP-Net
#
# RTP-Net's reference models (SmallUNet, SmallUNet+RTPLoss) are defined and trained in `l4s_benchmark.py`.

# %%
def upsample(t):
    return F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)


# %% [markdown]
# ### 3.1 RTP-Net building blocks

# %%
class DSRes(nn.Module):
    """depthwise-separable residual block: a cheap 3x3 per channel, a 1x1 to mix channels, plus a shortcut."""
    def __init__(self, cin, cout):
        super().__init__()
        self.depthwise = nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True))
        self.pointwise = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.pointwise(self.depthwise(x)) + self.shortcut(x))


def stage(cin, cout, downsample):
    """one encoder/decoder stage: optional 2x downsampling, then two residual blocks."""
    layers = [nn.MaxPool2d(2)] if downsample else []
    return nn.Sequential(*layers, DSRes(cin, cout), DSRes(cout, cout))


class OpticalEncoder(nn.Module):
    """reads the 12 sentinel-2 bands in two ways and lets the network decide how to mix them.

    - absolute view: the bands as normalised with training-set statistics.
    - relative view: the bands standardised within this one patch (removes haze / illumination / sensor offsets).
    both views go through the same first convolution (shared weights) but each view has its OWN batch norm.
    a shared batch norm would blend the two views' statistics into one running mean/variance, and at test time
    each view would then be normalised with numbers that describe a mixture of both (see the header, issue 6).
    a small gate looks at the patch's own band means and stds (a 24-number 'radiometric descriptor') and
    decides, per feature channel, how much of each view to use. only the current patch is used, so this is not leakage.

    view_merge='gate'  : the original convex mix  a * f_abs + (1 - a) * f_rel  (averaging cannot be undone: 0.5*4 + 0.5*0
                         looks the same as 0.5*0 + 0.5*4, so later layers cannot tell which view a response came from).
    view_merge='concat': stack both views and project them with a 1x1 convolution, so nothing is averaged away.
    """
    def __init__(self, widths=(32, 64, 128, 192), rdim=24, view_merge='gate'):
        super().__init__()
        self.view_merge = view_merge
        self.stem_conv = nn.Conv2d(12, widths[0], 3, padding=1, bias=False)                # shared weights
        self.bn_abs, self.bn_rel = nn.BatchNorm2d(widths[0]), nn.BatchNorm2d(widths[0])    # separate statistics
        if view_merge == 'gate':
            self.mix = nn.Sequential(nn.Linear(rdim, 64), nn.ReLU(inplace=True), nn.Linear(64, widths[0]))
        else:
            self.merge = nn.Sequential(nn.Conv2d(2 * widths[0], widths[0], 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        self.stages = nn.ModuleList([stage(widths[0], widths[0], False)] +
                                    [stage(widths[i - 1], widths[i], True) for i in range(1, len(widths))])

    def forward(self, xo):
        mu, sd = xo.mean((2, 3), keepdim=True), xo.std((2, 3), keepdim=True)
        x_rel = (xo - mu) / (sd + 1e-4)                                   # relative view
        r = torch.cat([mu.flatten(1), sd.flatten(1)], 1)                  # radiometric descriptor (12 means + 12 stds)
        f_abs = F.relu(self.bn_abs(self.stem_conv(xo)))                   # same conv weights for both views,
        f_rel = F.relu(self.bn_rel(self.stem_conv(x_rel)))                # but each view keeps its own batch-norm statistics
        if self.view_merge == 'gate':
            a = torch.sigmoid(self.mix(r))[:, :, None, None]              # 0..1 mixing weight per channel
            f, view_mix = a * f_abs + (1 - a) * f_rel, a.flatten(1)
        else:
            f, view_mix = self.merge(torch.cat([f_abs, f_rel], 1)), None  # no mixing weight to report
        feats = []
        for s in self.stages:                                             # resolutions 128, 64, 32, 16
            f = s(f); feats.append(f)
        return feats, r, view_mix


class TerrainEncoder(nn.Module):
    """reads DEM and slope, plus 'relative relief' = height minus the average height around the pixel.
    relief at two neighbourhood sizes (9 px ~ 90 m, 25 px ~ 250 m) shows scarps, gullies and hollows that
    absolute height cannot. reflect padding avoids fake relief at the patch border."""
    def __init__(self, widths=(16, 32, 64, 96), scales=(9, 25)):
        super().__init__()
        self.scales = scales
        self.stages = nn.ModuleList([stage(2 + len(scales), widths[0], False)] +
                                    [stage(widths[i - 1], widths[i], True) for i in range(1, len(widths))])

    def forward(self, dem, slope):
        relief = [dem - F.avg_pool2d(F.pad(dem, [k // 2] * 4, mode='reflect'), k, stride=1) for k in self.scales]
        f = torch.cat([dem, slope] + relief, 1)
        feats = []
        for s in self.stages:
            f = s(f); feats.append(f)
        return feats


class ReliabilityFusion(nn.Module):
    """at every pixel, decides how much to trust optical vs terrain evidence (two weights that sum to 1).
    the decision sees both feature maps and the radiometric descriptor, so it can lean on terrain
    when the optical image looks unusual (haze, shadow, a different sensor look)."""
    def __init__(self, c_opt, c_ter, rdim=24):
        super().__init__()
        self.proj_opt, self.proj_ter = nn.Conv2d(c_opt, c_opt, 1), nn.Conv2d(c_ter, c_opt, 1)
        self.gate = nn.Sequential(nn.Conv2d(c_opt + c_ter + rdim, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 2, 1))

    def forward(self, o, t, r):
        rmap = r[:, :, None, None].expand(-1, -1, *o.shape[2:])
        w = torch.softmax(self.gate(torch.cat([o, t, rmap], 1)), 1)      # w[:,0] optical, w[:,1] terrain
        return w[:, :1] * self.proj_opt(o) + w[:, 1:] * self.proj_ter(t), w[:, :1], w[:, 1:]


class ResidualFusion(nn.Module):
    """fusion without competition. F = joint(o, t) + g_o * P_o(o) + g_t * P_t(t), with two INDEPENDENT sigmoid gates.
    - joint(o, t) is a 1x1 convolution over both feature maps stacked: a direct path that always carries both modalities,
      so terrain cannot be switched off by the gate (in the softmax version the weights sum to 1, and the terrain weight
      at scale 2 was below 0.14% in all three saved runs).
    - the gates may add emphasis to either modality, or both, or neither.
    - the gate uses 1x1 convolutions: a 3x3 convolution with zero padding can see the patch border and turn it into a signal."""
    def __init__(self, c_opt, c_ter, rdim=24):
        super().__init__()
        self.joint = nn.Conv2d(c_opt + c_ter, c_opt, 1)
        self.proj_opt, self.proj_ter = nn.Conv2d(c_opt, c_opt, 1), nn.Conv2d(c_ter, c_opt, 1)
        self.gate = nn.Sequential(nn.Conv2d(c_opt + c_ter + rdim, 32, 1), nn.ReLU(inplace=True), nn.Conv2d(32, 2, 1))

    def forward(self, o, t, r):
        rmap = r[:, :, None, None].expand(-1, -1, *o.shape[2:])
        g = torch.sigmoid(self.gate(torch.cat([o, t, rmap], 1)))        # g[:,0] optical, g[:,1] terrain, independent
        return self.joint(torch.cat([o, t], 1)) + g[:, :1] * self.proj_opt(o) + g[:, 1:] * self.proj_ter(t), g[:, :1], g[:, 1:]


def logmeanexp(s, dim):
    """a smooth 'average' that leans towards the largest value (used to pool prototype scores)."""
    return torch.logsumexp(s, dim) - math.log(s.shape[dim])


@contextlib.contextmanager
def fp32_region(x):
    # switches mixed precision off inside the block (cosine similarities scaled by ~10 and logsumexp lose accuracy in bf16)
    if x.device.type in ('cuda', 'cpu'):
        with torch.autocast(device_type=x.device.type, enabled=False):
            yield
    else:
        yield


class PrototypeHead(nn.Module):
    """final classifier based on prototypes (typical feature vectors) built fresh for every image.

    - 7 learnable queries (3 landslide, 4 background) look over the 16x16 bottleneck features with attention
      and each pulls together a prototype for this image.
    - every pixel is compared (cosine similarity) with every prototype.
    - landslide score = how close the pixel is to the landslide prototypes minus how close it is to the
      background prototypes. several prototypes per class can cover different looks (fresh scar, debris, ...).
    the landslide queries' attention map is also returned; the loss nudges it towards where landslides are.
    """
    def __init__(self, c_tok, c_pix, n_fg=3, n_bg=4, d=32, stable=False):
        super().__init__()
        self.n_fg, self.d, self.stable = n_fg, d, stable          # stable: float32 head + similarity scale clamped to [1, 30]
        self.q = nn.Parameter(torch.randn(n_fg + n_bg, d) * 0.1)
        self.k, self.v = nn.Linear(c_tok, d), nn.Linear(c_tok, d)
        self.norm_t, self.norm_p = nn.LayerNorm(c_tok), nn.LayerNorm(d)
        self.embed = nn.Conv2d(c_pix, d, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))      # sharpness of the similarity (learned)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, tokens_map, pix):
        if self.stable:
            with fp32_region(tokens_map):
                return self.compute(tokens_map.float(), pix.float())
        return self.compute(tokens_map, pix)

    def compute(self, tokens_map, pix):
        B, C, H, W = tokens_map.shape
        tok = self.norm_t(tokens_map.flatten(2).transpose(1, 2))                                   # B x HW x C
        attn = torch.softmax(self.q @ self.k(tok).transpose(1, 2) / math.sqrt(self.d), -1)       # B x P x HW
        proto = self.norm_p(attn @ self.v(tok) + self.q)                                          # B x P x d
        e = F.normalize(self.embed(pix), dim=1); p = F.normalize(proto, dim=-1)
        scale = self.log_scale.clamp(0.0, math.log(30.0)).exp() if self.stable else self.log_scale.exp()
        sim = torch.einsum('bdhw,bpd->bphw', e, p) * scale
        logit = logmeanexp(sim[:, :self.n_fg], 1) - logmeanexp(sim[:, self.n_fg:], 1) + self.bias
        fg_attn = attn[:, :self.n_fg].mean(1).view(B, 1, H, W)                                    # sums to 1 per image
        return logit[:, None], fg_attn, proto


class RTPNet(nn.Module):
    """the three flags switch between the original design (defaults) and the revised one, one change at a time:
    view_merge 'gate' | 'concat'   how the absolute and relative optical views are combined
    fusion     'softmax' | 'residual'   optical-vs-terrain fusion: competing softmax weights | joint path + independent gates
    head       'proto' | 'residual'     'proto': logits come from the prototypes alone.
                                        'residual': logits = ordinary 1x1 conv logits + gamma * prototype logits (gamma starts at 0.1)
    stable_head  run the prototype head in float32 and clamp its similarity scale to [1, 30]"""
    def __init__(self, n_fg=3, n_bg=4, view_merge='gate', fusion='softmax', head='proto', stable_head=False):
        super().__init__()
        wo, wt = (32, 64, 128, 192), (16, 32, 64, 96)                     # optical / terrain widths per stage
        self.optical, self.terrain = OpticalEncoder(wo, view_merge=view_merge), TerrainEncoder(wt)
        Fusion = ResidualFusion if fusion == 'residual' else ReliabilityFusion
        self.fuse = nn.ModuleList([Fusion(o, t) for o, t in zip(wo, wt)])
        self.dec3, self.dec2, self.dec1 = stage(192 + 128, 128, False), stage(128 + 64, 64, False), stage(64 + 32, 32, False)
        self.aux3, self.aux2 = nn.Conv2d(128, 1, 1), nn.Conv2d(64, 1, 1)   # deep-supervision outputs
        self.head = PrototypeHead(192, 32, n_fg, n_bg, stable=stable_head)
        self.cnn_head, self.gamma = (nn.Conv2d(32, 1, 1), nn.Parameter(torch.tensor(0.1))) if head == 'residual' else (None, None)

    def forward(self, x, return_details=False):
        opt_feats, r, view_mix = self.optical(x[:, OPTICAL])
        ter_feats = self.terrain(x[:, DEM:DEM + 1], x[:, SLOPE:SLOPE + 1])
        fused, w_opt, w_ter = zip(*[f(o, t, r) for f, o, t in zip(self.fuse, opt_feats, ter_feats)])
        d3 = self.dec3(torch.cat([upsample(fused[3]), fused[2]], 1))      # 32x32
        d2 = self.dec2(torch.cat([upsample(d3), fused[1]], 1))            # 64x64
        d1 = self.dec1(torch.cat([upsample(d2), fused[0]], 1))            # 128x128
        proto_logits, attn, proto = self.head(fused[3], d1)
        cnn_logits = None
        if self.cnn_head is None:
            logits = proto_logits
        else:
            cnn_logits = self.cnn_head(d1); logits = cnn_logits + self.gamma * proto_logits
        if not return_details:
            return logits
        return {'logits': logits, 'aux': [self.aux2(d2), self.aux3(d3)], 'attention': attn, 'prototypes': proto,
                'fusion_weights': list(w_opt), 'terrain_weights': list(w_ter), 'view_mix': view_mix,
                'proto_logits': proto_logits, 'cnn_logits': cnn_logits}


MODEL_ZOO = {name: (lambda a=v['arch']: RTPNet(RTP_CFG['n_fg'], RTP_CFG['n_bg'], **a)) for name, v in VARIANTS.items()}

# validation prints: shapes, parameter counts, and the detailed outputs of rtp-net
with torch.no_grad():
    probe = torch.randn(2, 14, 128, 128)
    for name in MODELS:
        m = MODEL_ZOO[name]().eval(); out = m(probe, return_details=True)
        assert out['logits'].shape == (2, 1, 128, 128)
        print(f'{name:18s} logits {tuple(out["logits"].shape)} | params {sum(p.numel() for p in m.parameters()) / 1e6:.3f}M')
    out = RTPNet().eval()(probe, return_details=True)
    print('rtp-net extras: attention', tuple(out['attention'].shape), '| prototypes', tuple(out['prototypes'].shape),
          '| aux', [tuple(a.shape) for a in out['aux']], '| attention sums to', round(out['attention'][0].sum().item(), 3))
del m, out

# validation print: the two views must keep separate batch-norm statistics (feed a brightness-shifted batch in train mode)
enc = OpticalEncoder().train(); enc(torch.randn(8, 12, 32, 32) + 3.0)
gap = (enc.bn_abs.running_mean - enc.bn_rel.running_mean).abs().max().item()
print(f'batch-norm check: max |running_mean(abs) - running_mean(rel)| = {gap:.3f}')
assert gap > 1e-2, 'the two views share batch-norm statistics'
del enc

# %% [markdown]
# ## 4. Loss
#
# **RTPLoss** = a main segmentation term (chosen by `base`) + two optional RTP-Net-only terms:
# - deep supervision: the 32x32 and 64x64 decoder outputs must also predict the (downsampled) mask;
# - attention guidance: the landslide queries' 16x16 attention map should match where landslides are.
#   This is `KL(target || attention)`. The other direction is infinite when the target is 0 somewhere,
#   and it applies only to patches that contain a landslide.
#
# The `base` term:
# - `dice`     : standard BCE + Dice (the benchmark's loss; `criterion` in `l4s_common`).
# - `rtp`      : weighted BCE (landslide px x5) + Lovasz hinge (`SegLoss` in `l4s_common`) - this HURT, kept only for RTPNet-A.
# - `tversky`  : BCE + Tversky(alpha,beta); with beta>alpha a missed landslide costs more than a false alarm.
# - `ftversky` : BCE + (1 - Tversky)^gamma (focal Tversky): concentrates on the hard, rare pixels that are still wrong.
#
# All terms are computed in float32 (safe with mixed precision). The loss is an `nn.Module` with registered
# buffers, so it moves to the GPU together with the model (this fixes the original crash).

# %%
class RTPLoss(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        self.base = variant['base']
        self.seg = SegLoss(cfg['pos_weight'], cfg['lovasz_weight']) if self.base == 'rtp' else None
        self.tv_alpha, self.tv_beta, self.ft_gamma = cfg['tv_alpha'], cfg['tv_beta'], cfg['ft_gamma']
        # the deep-supervision bce uses the same positive weight as the main loss (1 = unweighted for the standard loss)
        self.register_buffer('pos_weight', torch.tensor([cfg['pos_weight'] if self.base == 'rtp' else 1.0]))
        self.deep_weight, self.attn_weight = variant['deep'], variant['attn']

    def main_loss(self, z, y):
        # z = float32 logits, y = target
        if self.base == 'rtp':
            return self.seg(z, y)                                            # SegLoss accepts a tensor or a dict
        bce = F.binary_cross_entropy_with_logits(z, y)
        if self.base == 'dice':
            return bce + dice_loss(z, y)
        if self.base == 'tversky':
            return bce + tversky_loss(z, y, self.tv_alpha, self.tv_beta)
        if self.base == 'ftversky':
            return bce + tversky_loss(z, y, self.tv_alpha, self.tv_beta) ** self.ft_gamma   # tversky_loss returns (1 - index)
        raise ValueError(f'unknown base loss {self.base!r}')

    def forward(self, out, y):
        # main segmentation loss
        main = self.main_loss(out['logits'].float(), y)
        deep = attn = y.new_zeros(())
        # deep supervision against the downsampled (soft) mask
        for aux in (out['aux'] if self.deep_weight > 0 else []):
            target = F.adaptive_avg_pool2d(y, aux.shape[-1])
            deep = deep + self.deep_weight * F.binary_cross_entropy_with_logits(aux.float(), target, pos_weight=self.pos_weight)
        # attention guidance: only for patches that contain at least one landslide pixel
        if self.attn_weight > 0:
            target = F.adaptive_avg_pool2d(y, out['attention'].shape[-1]).flatten(1)
            has_landslide = target.sum(1) > 0
            if has_landslide.any():
                t = target[has_landslide] / target[has_landslide].sum(1, keepdim=True)      # where the landslide is (sums to 1)
                a = out['attention'].float().flatten(1)[has_landslide].clamp_min(1e-8)
                attn = self.attn_weight * (t * (torch.log(t.clamp_min(1e-8)) - torch.log(a))).sum(1).mean()
        self.last_terms = {'main': main.detach(), 'deep': deep.detach(), 'attn': attn.detach()}   # weighted terms, logged per epoch
        return main + deep + attn


LOSSES = {name: RTPLoss(RTP_CFG, v) for name, v in VARIANTS.items()}

# validation prints: each loss on a random batch, and a check that a perfect prediction gives a small loss
y_chk = (torch.rand(2, 1, 128, 128) > 0.97).float()
with torch.no_grad():
    for name in MODELS:
        out = MODEL_ZOO[name]().eval()(torch.randn(2, 14, 128, 128), return_details=True)
        l = LOSSES[name](out, y_chk)
        print(f'{name:18s} loss on random input: {l.item():.4f}')
    perfect = {'logits': (y_chk * 2 - 1) * 20}
    print('seg loss on a perfect prediction:', round(SegLoss()(perfect, y_chk).item(), 4))

# %% [markdown]
# ## 5. Train and evaluate (shared engine)
#
# Same engine as the benchmark: early stopping on validation F1 @0.5 (patience 10, cap 150), warm-up + reduce-on-plateau
# LR, AdamW, gradient clipping, seeds from `L4S_SEEDS` (use the same seeds as the benchmark for paired comparisons).
# The best-validation checkpoint is evaluated once on test, at 0.5 and at the threshold tuned on validation.
# Runs are saved next to the benchmark runs: `runs_v2/block/<model>/seed<k>/`. These are the comparison of record;
# the TTA / ensemble numbers in 5b are reported separately so they never distort the apples-to-apples table.

# %%
ROWS = []
for name in MODELS:
    for seed in SEEDS:
        hist = train_one(name, MODEL_ZOO[name], DATA, seed, loss_fn=LOSSES[name])
        row = evaluate_run(name, MODEL_ZOO[name], DATA, seed); row['kind'] = 'rtp-study'
        ROWS.append(row)
        print(f'== {name}/seed{seed}: {hist["epochs_run"]} epochs (best {hist["best_epoch"]}) | val F1 {hist["best_val_f1"]:.4f} | '
              f'test F1 {row["test_f1"]:.4f} IoU {row["test_iou"]:.4f} AP {row["test_ap"]:.4f}', flush=True)
RUNS = pd.DataFrame(ROWS)
RUNS.to_csv(OUT_DIR / 'rtp_runs.csv', index=False)

# validation prints
print('runs:', len(RUNS), '| expected:', len(MODELS) * len(SEEDS), '| device:', DATA['device'])

# %% [markdown]
# ## 5b. Extra gains: test-time augmentation (TTA) and seed ensemble
#
# These are two cheap, legitimate ways to raise F1 without retraining. They are reported in their OWN table so they
# never contaminate the comparison in section 7.
#
# - **TTA**: average the predicted probability over the 8 dihedral transforms (4 rotations x optional flip) of each
#   patch, undoing each transform before averaging. For a single model, per seed.
# - **Ensemble**: average the probability maps of all seeds of one model (plain, and with TTA).
#
# The threshold for every TTA/ensemble number is tuned on the (TTA/ensemble) VALIDATION probabilities and applied
# once to test - the same discipline as `evaluate_run`. **To compare these against the benchmark you must apply the
# same TTA/ensemble to the benchmark models** (TTA helps every model); treat section 7 as the fair comparison and
# these as "what the final deployed model could score".

# %%
def _dihedral_forward(x, k, flip):
    xx = torch.rot90(x, k, (2, 3))
    return xx.flip(3) if flip else xx


def _dihedral_inverse(p, k, flip):
    if flip:
        p = p.flip(3)
    return torch.rot90(p, -k, (2, 3))


@torch.no_grad()
def predict_tta(model, data, part, protocol=PROTOCOL):
    """sigmoid probabilities averaged over the 8 dihedral transforms; returns (probs[n,128,128] float32, targets uint8)."""
    model.eval(); dev = data['device']; probs, ys = [], []
    for x, y in data['td'].iterate(part, protocol['eval_batch_size']):
        acc = None
        for k in range(4):
            for flip in (False, True):
                xx = _dihedral_forward(x, k, flip)
                if use_channels_last(dev, protocol):
                    xx = xx.contiguous(memory_format=torch.channels_last)
                with autocast(dev, protocol):
                    z = logits_of(model(xx)).float()
                p = _dihedral_inverse(torch.sigmoid(z), k, flip)
                acc = p if acc is None else acc + p
        probs.append((acc / 8.0)[:, 0].cpu()); ys.append(y[:, 0].to(torch.uint8).cpu())
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def predict_plain(model, data, part, protocol=PROTOCOL):
    pv, yv, _ = predict(model, data, part, protocol)         # l4s_common.predict
    return pv, yv


def _score_row(name, kind, pv, yv, pt, yt):
    from sklearn.metrics import average_precision_score
    thr = tune_threshold(pv, yv)
    s05, sopt = scores(confusion(pt, yt, PROTOCOL['threshold'])), scores(confusion(pt, yt, thr))
    empty = ~yt.reshape(len(yt), -1).any(1)
    row = dict(model=name, kind=kind, thr_val_opt=thr,
               test_f1=s05['f1'], test_iou=s05['iou'], test_precision=s05['precision'], test_recall=s05['recall'],
               test_macro_f1=s05['macro_f1'], test_miou=s05['miou'],
               **{f'test_{k}@valthr': v for k, v in sopt.items()},
               test_ap=float(average_precision_score(yt.ravel(), pt.ravel())),
               empty_patch_fp_rate=float((pt[empty] >= PROTOCOL['threshold']).reshape(empty.sum(), -1).any(1).mean()))
    row.update(object_recall(pt.astype(np.float32), yt, PROTOCOL['threshold']))
    return row


EXTRA = []
if USE_TTA:
    for name in MODELS:
        seed_val_plain, seed_test_plain, seed_val_tta, seed_test_tta, yv0, yt0 = [], [], [], [], None, None
        for seed in SEEDS:
            if not (run_dir(DATA, name, seed) / 'best.pt').exists():
                print(f'  {name}/seed{seed}: no checkpoint, skipping TTA'); continue
            model, _ = load_best(name, MODEL_ZOO[name], DATA, seed)
            pv, yv = predict_plain(model, DATA, 'val'); pt, yt = predict_plain(model, DATA, 'test')
            pvt, _ = predict_tta(model, DATA, 'val');   ptt, _ = predict_tta(model, DATA, 'test')
            yv0, yt0 = yv, yt
            seed_val_plain.append(pv); seed_test_plain.append(pt); seed_val_tta.append(pvt); seed_test_tta.append(ptt)
            # per-seed: single model, with TTA
            r = _score_row(name, 'single+TTA', pvt, yv, ptt, yt); r['seed'] = seed; EXTRA.append(r)
        if seed_test_plain:
            # ensemble over seeds: average probability maps (plain, and TTA)
            ens = _score_row(name, 'ensemble', np.mean(seed_val_plain, 0), yv0, np.mean(seed_test_plain, 0), yt0)
            ensT = _score_row(name, 'ensemble+TTA', np.mean(seed_val_tta, 0), yv0, np.mean(seed_test_tta, 0), yt0)
            ens['n_seeds'] = ensT['n_seeds'] = len(seed_test_plain)
            EXTRA += [ens, ensT]

if EXTRA:
    EXTRA_DF = pd.DataFrame(EXTRA)
    EXTRA_DF.to_csv(OUT_DIR / 'rtp_tta_ensemble.csv', index=False)
    cols = ['model', 'kind', 'seed', 'n_seeds', 'test_f1', 'test_f1@valthr', 'test_recall', 'empty_patch_fp_rate',
            'objrec <50 px', 'objrec 50-200 px']
    cols = [c for c in cols if c in EXTRA_DF.columns]
    print('\n--- TTA / ensemble extras (NOT comparable to the benchmark unless it also uses TTA) ---')
    display(EXTRA_DF[cols].round(4))
    # a compact per-model summary: best single@0.5, single+TTA mean, ensemble, ensemble+TTA
    plain_mean = RUNS.groupby('model')['test_f1'].mean()
    for name in MODELS:
        g = EXTRA_DF[EXTRA_DF.model == name]
        single_tta = g[g.kind == 'single+TTA']['test_f1']
        ens = g[g.kind == 'ensemble']['test_f1']; ensT = g[g.kind == 'ensemble+TTA']['test_f1']
        print(f'{name:18s} plain mean {plain_mean.get(name, float("nan")):.4f} | '
              f'single+TTA mean {single_tta.mean() if len(single_tta) else float("nan"):.4f} | '
              f'ensemble {ens.iloc[0] if len(ens) else float("nan"):.4f} | '
              f'ensemble+TTA {ensT.iloc[0] if len(ensT) else float("nan"):.4f}')
else:
    print('TTA/ensemble extras skipped (L4S_TTA=0 or no checkpoints yet)')

# %% [markdown]
# ## 6. RTP-Net diagnostics (validation set)
#
# Computed on the **validation** patches, never on test, so the test set is not used to steer design decisions.
# Checks that the parts of RTP-Net do what they were designed for:
# - `optical_weight_sK` (+ `_p10/_p50/_p90`) and `terrain_weight_sK`: the optical / terrain weights at scale K. With softmax
#   fusion they sum to 1; with residual fusion they are independent gates (both can be high or low). Percentiles show the
#   spread over pixels, because an average of 0.5 can hide a gate that is 0.99 in one half of the image and 0.01 in the
#   other (percentiles are the mean of per-batch percentiles, so approximate);
# - `val_f1_no_terrain` / `terrain_f1_drop`: validation F1 with the DEM and slope inputs set to their training mean (so the
#   relief maps become flat), and how much F1 that costs. A drop near 0 means the network is not using terrain, whatever the gates say;
# - `attn_entropy`: 1 = attention spread evenly, 0 = on a single spot (`_pos` / `_neg`: patches with / without landslide);
# - `attn_border_share`: share of attention on the outer ring of the 16x16 map (even spread would be 0.23);
# - `proto_fg_cos` / `proto_bg_cos`: highest similarity between two prototypes of the SAME class, averaged over images
#   (near 1 = they collapsed into one); `proto_fgbg_cos`: mean similarity between a landslide and a background prototype;
# - `view_mix_abs`: how much the absolute view is used vs the within-patch view (only for view_merge='gate'; stuck at 0 or 1 = one view is ignored);
# - residual head only: `gamma` and `proto_branch_share` (share of the final logit's spread that comes from the prototype branch);
# - `similarity_scale`: the learned sharpness of the prototype similarity (the stable head clamps it to [1, 30]).

# %%
@torch.no_grad()
def rtp_diagnostics(model, data, part='val'):
    model.eval(); acc, cnt = {}, {}
    n_fg = RTP_CFG['n_fg']
    def add(k, v, n):                                    # running weighted mean; skips empty groups
        if n > 0:
            acc[k] = acc.get(k, 0.0) + v * n; cnt[k] = cnt.get(k, 0) + n
    for x, y in data['td'].iterate(part, PROTOCOL['eval_batch_size']):
        out = model(x, return_details=True); n = len(x)
        has = y.flatten(1).sum(1) > 0                    # which patches contain a landslide
        a = out['attention'].float().flatten(1)
        ent = -(a * a.clamp_min(1e-12).log()).sum(1) / math.log(a.shape[1])
        border = torch.zeros(out['attention'].shape[-2:], dtype=torch.bool, device=a.device)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        bshare = out['attention'][:, 0][:, border].sum(1)
        p = F.normalize(out['prototypes'].float(), dim=-1); sim = p @ p.transpose(1, 2)           # B x P x P
        def within_max(s_):                              # highest off-diagonal similarity inside one class
            return s_[:, ~torch.eye(s_.shape[1], dtype=torch.bool, device=s_.device)].max(1).values.mean().item()
        add('attn_entropy', ent.mean().item(), n); add('attn_border_share', bshare.mean().item(), n)
        add('attn_entropy_pos', ent[has].mean().item() if has.any() else 0, int(has.sum()))
        add('attn_entropy_neg', ent[~has].mean().item() if (~has).any() else 0, int((~has).sum()))
        add('attn_border_share_pos', bshare[has].mean().item() if has.any() else 0, int(has.sum()))
        add('attn_border_share_neg', bshare[~has].mean().item() if (~has).any() else 0, int((~has).sum()))
        add('proto_fg_cos', within_max(sim[:, :n_fg, :n_fg]), n); add('proto_bg_cos', within_max(sim[:, n_fg:, n_fg:]), n)
        add('proto_fgbg_cos', sim[:, :n_fg, n_fg:].mean().item(), n)
        if out['view_mix'] is not None:
            add('view_mix_abs', out['view_mix'].mean().item(), n)
        if out['cnn_logits'] is not None:
            sp = (model.gamma * out['proto_logits'].float()).flatten(1).std(1); sc = out['cnn_logits'].float().flatten(1).std(1)
            add('proto_branch_share', (sp / (sp + sc + 1e-8)).mean().item(), n)
        for s_i, (w, wt) in enumerate(zip(out['fusion_weights'], out['terrain_weights'])):
            w = w.float().flatten()
            if w.numel() > 16_000_000: w = w[::w.numel() // 16_000_000 + 1]     # torch.quantile size limit
            q = torch.quantile(w, torch.tensor([0.1, 0.5, 0.9], device=w.device))
            add(f'optical_weight_s{s_i + 1}', w.mean().item(), n); add(f'terrain_weight_s{s_i + 1}', wt.float().mean().item(), n)
            for name_, v in zip(('p10', 'p50', 'p90'), q.tolist()): add(f'optical_weight_s{s_i + 1}_{name_}', v, n)
    d = {k: acc[k] / cnt[k] for k in acc}
    d['similarity_scale'] = (model.head.log_scale.clamp(0.0, math.log(30.0)) if model.head.stable else model.head.log_scale).exp().item()
    if model.gamma is not None:
        d['gamma'] = model.gamma.item()
    return d


@torch.no_grad()
def terrain_ablation(model, data, part='val'):
    # validation F1 with and without terrain: DEM and slope are set to 0 (= the training mean after normalisation)
    model.eval(); dev = data['device']; cnt = {k: dict(tp=0, fp=0, fn=0, tn=0) for k in ('normal', 'no_terrain')}
    for x, y in data['td'].iterate(part, PROTOCOL['eval_batch_size']):
        for k in cnt:
            xx = x.clone()
            if k == 'no_terrain':
                xx[:, DEM] = 0; xx[:, SLOPE] = 0
            if use_channels_last(dev): xx = xx.contiguous(memory_format=torch.channels_last)
            with autocast(dev):
                z = logits_of(model(xx))
            pred, yb = torch.sigmoid(z.float()) >= PROTOCOL['threshold'], y > 0.5
            for key, v in (('tp', pred & yb), ('fp', pred & ~yb), ('fn', ~pred & yb), ('tn', ~pred & ~yb)):
                cnt[k][key] += int(v.sum())
    f_n, f_t = scores(cnt['normal'])['f1'], scores(cnt['no_terrain'])['f1']
    return dict(val_f1_normal=f_n, val_f1_no_terrain=f_t, terrain_f1_drop=f_n - f_t)


DIAG = {}
for name in MODELS:
    rows = []
    for seed in SEEDS:
        if not (run_dir(DATA, name, seed) / 'best.pt').exists():
            continue
        fp = run_dir(DATA, name, seed) / 'diagnostics_val.json'                 # val-only file name: older diagnostics were computed on test
        if fp.exists():
            d = json.load(open(fp))
        else:
            model, _ = load_best(name, MODEL_ZOO[name], DATA, seed)
            d = dict(rtp_diagnostics(model, DATA), **terrain_ablation(model, DATA)); json.dump(d, open(fp, 'w'), indent=1)
        rows.append(dict(seed=seed, **d))
    if not rows:
        print(f'--- {name}: no checkpoints yet'); continue
    DIAG[name] = pd.DataFrame(rows).set_index('seed')
    print(f'--- {name}'); display(DIAG[name].round(3).T)
    D = DIAG[name]; gates = D.filter(regex=r'^optical_weight_s\d$')
    # validation prints
    print('diagnostic rows:', len(D), '| prototype collapse within a class (cos > 0.95):', bool(((D.proto_fg_cos > 0.95) | (D.proto_bg_cos > 0.95)).any()),
          '| optical gate saturated (mean > 0.95 or < 0.05 at some scale):', bool(((gates > 0.95) | (gates < 0.05)).any().any()),
          '| F1 lost without terrain:', D.terrain_f1_drop.round(4).tolist())

# %% [markdown]
# ## 7. Results, compared with the benchmark
#
# The table includes every run under `runs_v2/block/` trained with this exact protocol version: these RTP models,
# the benchmark networks if `l4s_benchmark.py` has been run, and the classical baselines B0/B1/B2. They all share
# the same split and the same training rules, so the numbers are directly comparable. With one run per model
# there is no spread: treat F1 differences below ~0.01 as noise. With more seeds, read the mean, the std and the
# per-seed numbers; overlapping min-max ranges do **not** show that two models are equivalent. The paired table
# compares each RTP model with SmallUNet seed by seed (same seed = same data order and augmentation stream).
# These are the PLAIN (non-TTA) metrics - the comparison of record. The TTA/ensemble numbers from 5b are not here.
#
# Every `F1` here is the landslide-class F1 pooled over all test pixels; the `macro` columns average the landslide and
# background classes (what the project proposal asks for; `miou` likewise). The `@valthr` columns use the threshold that
# maximises F1 on the validation set (chosen once per run, then frozen); the plain columns use 0.5. Weighted losses
# shift probabilities upwards, so compare models at both operating points.

# %%
def collect_block_runs():
    # gather every test_metrics.json trained under the current protocol version on the block split
    rows = []
    for fp in glob.glob(str(OUT_DIR / 'block' / '*' / 'seed*' / 'test_metrics.json')):
        h = json.load(open(os.path.join(os.path.dirname(fp), 'history.json')))
        if h.get('protocol_version') == PROTOCOL_VERSION:
            r = json.load(open(fp))
            for k in ('device', 'amp_dtype'):             # older metric files lack these; take them from the training history
                if r.get(k) is None and h.get(k) is not None: r[k] = h[k]
            rows.append(r)
    df = pd.DataFrame(rows)
    cl = OUT_DIR / 'block' / f'classical_{PROTOCOL_VERSION}.csv'
    if cl.exists():
        df = pd.concat([df, pd.read_csv(cl)], ignore_index=True)
    return df


ALL = collect_block_runs()
TAB = summarise(ALL, 'test_f1').rename(columns={'mean': 'F1 mean', 'std': 'F1 std', 'min': 'F1 min', 'max': 'F1 max'})
for metric in ['test_iou', 'test_precision', 'test_recall', 'test_macro_f1', 'test_macro_precision', 'test_macro_recall', 'test_miou',
               'test_ap', 'test_f1@valthr', 'test_precision@valthr', 'test_recall@valthr', 'thr_val_opt']:
    if metric in ALL:
        m = ALL.groupby('model')[metric].agg(['mean', 'std'])
        TAB[f'{metric} mean'] = TAB.model.map(m['mean']); TAB[f'{metric} std'] = TAB.model.map(m['std'])
TAB['params_M'] = TAB.model.map(ALL.groupby('model')['params_M'].first())
TAB['epochs_run'] = TAB.model.map(ALL.groupby('model')['epochs_run'].mean()) if 'epochs_run' in ALL else np.nan
TAB = TAB.drop(columns='split')
TAB.to_csv(OUT_DIR / 'rtp_vs_benchmark_summary.csv', index=False)
display(TAB.round(4))

# validation prints
print('models in table:', len(TAB), '| runs:', len(ALL), '| highest mean F1@0.5:', TAB.iloc[0]['model'])
hardware_report(ALL)                           # device / precision per model; mixed hardware makes seed spreads hard to read
print('rtp study:', TAB[TAB.model.isin(MODELS)][['model', 'F1 mean', 'F1 std']].round(4).to_dict('records'))

# paired comparison: per seed, F1(model) - F1(SmallUNet); only seeds that both models have
def paired(metric):
    rows = []
    ref = ALL[ALL.model == 'SmallUNet'].set_index('seed')[metric] if 'SmallUNet' in set(ALL.model) else None
    if ref is None: return pd.DataFrame()
    for name in [m for m in TAB.model if m in set(MODELS) | {'SmallUNet+RTPLoss', 'SmallUNet-0.6M', 'RTPNet'} and m != 'SmallUNet']:
        v = ALL[ALL.model == name].set_index('seed')[metric]; common = v.index.intersection(ref.index)
        if len(common) == 0: continue
        d = (v[common] - ref[common])
        rows.append(dict(model=name, metric=metric, n_pairs=len(common), mean_diff=d.mean(), std_diff=d.std(ddof=1) if len(d) > 1 else np.nan,
                         wins=int((d > 0).sum())))
    return pd.DataFrame(rows)

PAIRED = pd.concat([paired('test_f1'), paired('test_f1@valthr')], ignore_index=True)
if len(PAIRED):
    display(PAIRED.round(4)); PAIRED.to_csv(OUT_DIR / 'rtp_paired_vs_smallunet.csv', index=False)
    print('paired rows:', len(PAIRED), '| needs SmallUNet runs from l4s_benchmark.py on the same seeds')
else:
    print('paired comparison skipped: no SmallUNet runs found (run l4s_benchmark.py with the same seeds first)')

# %% [markdown]
# ## 8. Charts: test F1 per model and training curves

# %%
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']      # fixed categorical order (cvd-checked)
INK, MUTED, GREY, SURF = '#0b0b0b', '#52514e', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.titleweight': 'bold', 'axes.titlesize': 11})


def style(ax, axis='y'):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis=axis, alpha=0.25); ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(TAB)), 4))
xs = np.arange(len(TAB)); cols = [PAL[0] if m in MODELS else GREY for m in TAB.model]
ax.bar(xs, TAB['F1 mean'], 0.65, color=cols, edgecolor=SURF, linewidth=1)
ax.errorbar(xs, TAB['F1 mean'], yerr=[TAB['F1 mean'] - TAB['F1 min'], TAB['F1 max'] - TAB['F1 mean']], fmt='none', ecolor=INK, capsize=3, elinewidth=1)
for x_, v in zip(xs, TAB['F1 mean']):
    ax.text(x_, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, color=INK)
ax.set_xticks(xs); ax.set_xticklabels(TAB.model, rotation=25, ha='right'); ax.set_ylim(0, 1)
ax.set_ylabel('test F1'); ax.set_title('Block-split test F1 - blue: RTP-Net, grey: benchmark / classical' + ('; whiskers = min-max over seeds' if len(SEEDS) > 1 else ''))
style(ax); plt.tight_layout(); plt.savefig(FIG_DIR / 'rtp_vs_benchmark_f1.png', dpi=130); plt.show()
print('bars:', len(TAB))

avail = [name for name in MODELS if any((run_dir(DATA, name, s) / 'history.json').exists() for s in SEEDS)]
if avail:
    fig, axes = plt.subplots(2, len(avail), figsize=(4.2 * len(avail), 6.4), sharex=True, sharey='row', squeeze=False)
    for c, name in enumerate(avail):
        for k, seed in enumerate(SEEDS):
            hp = run_dir(DATA, name, seed) / 'history.json'
            if not hp.exists(): continue
            e = pd.DataFrame(json.load(open(hp))['epochs'])
            axes[0, c].plot(e.epoch, e.val_f1, color=PAL[k % len(PAL)], lw=1.8, label=f'seed {seed}')
            axes[1, c].plot(e.epoch, e.val_loss, color=PAL[k % len(PAL)], lw=1.8)
        axes[0, c].set_title(name); style(axes[0, c]); style(axes[1, c]); axes[1, c].set_xlabel('epoch')
    axes[0, 0].set_ylabel('val F1 @0.5'); axes[1, 0].set_ylabel('val loss (standard bce+dice)'); axes[0, 0].legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / 'rtp_training_curves.png', dpi=120); plt.show()
    print('curve panels:', len(avail), '| lines per panel up to:', len(SEEDS))

# %% [markdown]
# ## 9. Visual check: RTP-Net predictions with fusion weights and attention
#
# **Validation** patches that contain landslides (the test set is kept out of design decisions). Columns: RGB,
# ground truth, predicted probability, mask at 0.5, optical trust at full resolution (yellow = optical, dark = terrain),
# and the landslide attention map. Shown for the first model in `MODELS`, at its median seed (by validation F1).

# %%
if MODELS and len(RUNS):
    shown = MODELS[0]
    r = RUNS[RUNS.model == shown].sort_values('val_f1'); seed = int(r.iloc[len(r) // 2].seed)       # median seed
    model, _ = load_best(shown, MODEL_ZOO[shown], DATA, seed)
    te = DATA['split']['val']; cov = DATA['Y'][te].reshape(len(te), -1).mean(1)
    order = [j for j in np.argsort(-cov) if cov[j] > 0]                                            # val patches with a landslide, large -> small
    pos = sorted({min(len(order) - 1, int(q * len(order))) for q in (0.02, 0.15, 0.4, 0.7)}) if order else []   # spread over the size range
    pick = [te[order[j]] for j in pos]
    fig, ax = plt.subplots(len(pick), 6, figsize=(15, 2.6 * len(pick)), squeeze=False)
    titles = ['RGB (B4,B3,B2)', 'ground truth', 'probability', 'mask (0.5)', 'optical trust', 'landslide attention']
    with torch.no_grad():
        for row_, i in enumerate(pick):
            x, y = DATA['td'].batch([i]); out = model(x, return_details=True)
            prob = torch.sigmoid(out['logits'].float())[0, 0].cpu().numpy()
            raw = DATA['X'][i][[3, 2, 1]].astype(np.float32).transpose(1, 2, 0); lo, hi = np.percentile(raw, [2, 98])
            ax[row_, 0].imshow(np.clip((raw - lo) / (hi - lo + 1e-6), 0, 1)); ax[row_, 0].set_ylabel(f'patch {i + 1}', fontsize=8)
            ax[row_, 1].imshow(y[0, 0].cpu(), cmap='gray')
            fig.colorbar(ax[row_, 2].imshow(prob, vmin=0, vmax=1, cmap='magma'), ax=ax[row_, 2], fraction=0.046)
            ax[row_, 3].imshow(prob >= 0.5, cmap='gray')
            fig.colorbar(ax[row_, 4].imshow(out['fusion_weights'][0][0, 0].float().cpu(), vmin=0, vmax=1, cmap='viridis'), ax=ax[row_, 4], fraction=0.046)
            fig.colorbar(ax[row_, 5].imshow(out['attention'][0, 0].float().cpu(), cmap='magma'), ax=ax[row_, 5], fraction=0.046)
    for c, t in enumerate(titles): ax[0, c].set_title(t, fontsize=9)
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(FIG_DIR / 'rtp_predictions.png', dpi=110); plt.show()
    # validation prints
    print('model shown:', shown, '| seed:', seed, '| validation patches:', [int(i) + 1 for i in pick])

r"""
common.py  --  Shared pieces of the self-supervised segmentation critic
=======================================================================

THE METHOD IN ONE SENTENCE
--------------------------
Corrupt the candidate segmentations ourselves (so we know exactly where the
damage is), train a network to find that damage from the image, then point the
network at the real candidates and count how much "damage" it sees.

MATHS
-----
Critic: a U-Net  p_θ(x ; I, u) ∈ [0, 1]  = probability that label u is wrong at
pixel x, given image I.

Training (no ground truth):
    u        a candidate label (ALL candidates are used, no filtering)
    u' = C(u)  random synthetic corruption (dataset-specific menu)
    t(x) = 1[u'(x) != u(x)]           free answer key
    L(θ) = - E Σ_x [ w t log p_θ(x; I, u') + (1 - t) log(1 - p_θ(x; I, u')) ]
The minimiser is p*(x) = P(pixel x was damaged | I, u').  Because the critic sees
the image, it must learn image-label consistency.

Score of a real (never modified) candidate v:
    R(v) = Σ_x p_θ(x ; I, v)          expected number of wrong pixels; lower = better
In 3D the critic is applied slice by slice and R is summed over the volume.
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
LR = 1e-3
POS_WEIGHT = 4.0       # damaged pixels are rare -> up-weight them in the BCE


# ============================================================================
# Network
# ============================================================================
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class CriticUNet(nn.Module):
    """(image, label channels) -> per-pixel logit of 'the label is wrong here'.
    n_label_ch = number of classes (one-hot) for multi-class labels, 1 for binary."""

    def __init__(self, n_label_ch, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([conv_block(1 + n_label_ch, c[0]), conv_block(c[0], c[1]),
                                  conv_block(c[1], c[2]), conv_block(c[2], c[3])])
        self.dec = nn.ModuleList([conv_block(c[3] + c[2], c[2]), conv_block(c[2] + c[1], c[1]),
                                  conv_block(c[1] + c[0], c[0])])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, img, lab):                     # img (B,1,H,W), lab (B,C,H,W)
        x = torch.cat([img, lab], 1)
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for blk, sk in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, sk], 1))
        return self.head(x)[:, 0]


# ============================================================================
# Training (identical for every dataset; only make_batch differs)
# ============================================================================
def train_critic(n_label_ch, make_batch, n_steps, log):
    """make_batch(rng) -> (image (B,1,H,W), corrupted label (B,C,H,W), target (B,H,W)) on DEVICE."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = CriticUNet(n_label_ch).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=n_steps)
    pw = torch.tensor(POS_WEIGHT, device=DEVICE)
    t0, run = time.time(), 0.0
    net.train()
    for step in range(1, n_steps + 1):
        im, lab, tgt = make_batch(rng)
        loss = F.binary_cross_entropy_with_logits(net(im, lab), tgt, pos_weight=pw)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        run += loss.item()
        if step % 250 == 0:
            log(f"    step {step:5d}/{n_steps}  loss {run / 250:.4f}  ({time.time() - t0:.0f}s)")
            run = 0.0
    net.eval()
    return net


def augment(im, *labs, rng):
    """Same random rotation by 90° multiples + horizontal flip for image and labels."""
    t = int(rng.integers(4))
    flip = rng.random() < 0.5
    out = []
    for a in (im,) + labs:
        a = np.rot90(a, t, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    return out


# ============================================================================
# Scoring binary volumes slice by slice (3D datasets)
# ============================================================================
@torch.no_grad()
def score_volumes(net, I, S, keep_slice=None, bs=16):
    """I: (Z,H,W) float32 image, S: (K,Z,H,W) bool candidates.
    Returns R (K,) and, optionally, the critic maps (K,H,W) at slice keep_slice.
    Slices where all K candidates are identical add the same amount to every R,
    so they cannot change the ranking and are skipped."""
    differ = np.flatnonzero((S != S[:1]).any(axis=(0, 2, 3)))
    It = torch.from_numpy(I).to(DEVICE)
    R = np.zeros(len(S))
    maps = np.zeros((len(S),) + I.shape[1:], np.float32) if keep_slice is not None else None
    amp = dict(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda")
    for k in range(len(S)):
        Sk = torch.from_numpy(S[k]).to(DEVICE)
        for i in range(0, len(differ), bs):
            z = torch.from_numpy(differ[i:i + bs]).to(DEVICE)
            with torch.autocast(**amp):
                R[k] += torch.sigmoid(net(It[z][:, None], Sk[z][:, None].float()).float()).sum().item()
        if keep_slice is not None:
            with torch.autocast(**amp):
                maps[k] = torch.sigmoid(net(It[keep_slice][None, None],
                                            Sk[keep_slice][None, None].float()).float())[0].cpu().numpy()
    return R, maps


# ============================================================================
# Evaluation helpers (ground truth used ONLY here)
# ============================================================================
def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-8)


def evaluate_ranking(df, group_col, score_cols, log):
    """df: one row per candidate with 'true_dice' and score columns (higher = better).
    pick = true Dice of the top-ranked candidate; gap = (pick - random) / (best - random)."""
    res = {}
    for col in score_cols:
        taus, picks, gaps = [], [], []
        for _, g in df.groupby(group_col):
            taus.append(kendalltau(g[col], g.true_dice).statistic)
            p = g.true_dice.values[np.argmax(g[col].values)]
            picks.append(p)
            gaps.append((p - g.true_dice.mean()) / (g.true_dice.max() - g.true_dice.mean() + 1e-12))
        res[col] = dict(tau=np.nanmean(taus), pick=np.mean(picks), gap_closed=np.mean(gaps))
    T = pd.DataFrame(res).T
    log(T.round(3).to_string())
    g = df.groupby(group_col).true_dice
    log(f"random pick {g.mean().mean():.3f}   best possible {g.max().mean():.3f}")
    return T


def make_logger(path):
    f = open(path, "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True); f.write(msg + "\n"); f.flush()
    return log

r"""
critic_cryoet.py  --  Self-supervised critic for the 3D cryo-ET synaptic-vesicle dataset
=======================================================================================

DATA:  <data>/image/<ROI>.tiff, <data>/segmentations/<ROI>_pred_*.tif (binary
vesicle MEMBRANES: thin shells, rings in a 2D slice), optional
<data>/sample_groundtruth/<ROI>_gt.tiff (used ONLY for evaluation).

The critic works slice by slice on (image slice, label slice); a candidate
volume is scored by R = Σ_slices Σ_x p_θ.

CORRUPTIONS (mimic the error types seen among the candidates)
  thicken  dilate the rings by 1-2 px (everywhere or in a smooth region)   [drawn twice as often]
  thin     erode the rings by 1 px (small vesicles vanish)                 [drawn twice as often]
  delete   remove 20-70% of the rings (missed vesicles)
  speckle  isolated 1-px specks (and some holes)
  break    cut a gap into rings
  fake     draw 1-2 spurious rings
  warp     smooth random displacement (wobbly boundaries)

Run:  python critic_cryoet.py --data CryoET_Synaptic_Vesicle
      -> <out>/cryoet/scores.csv (all ROIs), evaluation on ROIs with ground truth
"""

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

from common import CriticUNet, DEVICE, train_critic, score_volumes, dice, evaluate_ranking, augment, make_logger

CROP = 128              # a vesicle is ~25 px across
N_CROPS_PER_ROI = 200
P_FG_CROP = 0.85        # fraction of crops centred on labelled membrane
BATCH = 16
N_STEPS = 4000
P_CLEAN = 0.2


# ============================================================================
# Data
# ============================================================================
def roi_ids(root):
    return sorted(Path(p).stem for p in glob.glob(str(root / "image" / "*.tif*")))


def pred_paths(root, rid):
    return sorted(glob.glob(str(root / "segmentations" / f"{rid}_pred_*.tif*")))


def gt_path(root, rid):
    hits = glob.glob(str(root / "sample_groundtruth" / f"{rid}_gt.tif*"))
    return hits[0] if hits else None


def load_image(root, rid):
    path = glob.glob(str(root / "image" / f"{rid}.tif*"))[0]
    im = tifffile.imread(path).astype(np.float32)
    lo, hi = np.percentile(im[::4, ::8, ::8], [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def load_preds(root, rid):
    return np.stack([tifffile.imread(p) > 0 for p in pred_paths(root, rid)])      # (K, Z, H, W)


def build_cache(root, rois, cache, rng):
    """Random 128x128 training crops.  The K candidate labels of a crop are stored as
    one integer bit mask (bit k = candidate k) to save memory."""
    if cache.exists():
        d = np.load(cache)
        return d["img"], d["mask"], d["roi"], d["n_cand"]
    imgs, masks, roi_idx, n_cand = [], [], [], []
    for r, rid in enumerate(rois):
        t0 = time.time()
        I = load_image(root, rid); S = load_preds(root, rid)
        n_cand.append(len(S))
        M = np.zeros(S.shape[1:], np.uint32)
        for k in range(len(S)):
            M |= (S[k].astype(np.uint32) << k)
        Z, H, W = M.shape
        fg = np.flatnonzero(M)
        for _ in range(N_CROPS_PER_ROI):
            if len(fg) and rng.random() < P_FG_CROP:
                z, y, x = np.unravel_index(fg[rng.integers(len(fg))], M.shape)
            else:
                z, y, x = rng.integers(Z), rng.integers(H), rng.integers(W)
            y0 = int(np.clip(y - CROP // 2, 0, H - CROP)); x0 = int(np.clip(x - CROP // 2, 0, W - CROP))
            imgs.append(I[z, y0:y0 + CROP, x0:x0 + CROP].astype(np.float16))
            masks.append(M[z, y0:y0 + CROP, x0:x0 + CROP])
            roi_idx.append(r)
        print(f"  cached {rid} ({time.time() - t0:.0f}s)", flush=True)
        del I, S, M
    out = dict(img=np.stack(imgs), mask=np.stack(masks), roi=np.array(roi_idx), n_cand=np.array(n_cand))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out["img"], out["mask"], out["roi"], out["n_cand"]


# ============================================================================
# Corruptions of a binary membrane label (2D crop, bool)
# ============================================================================
def smooth_region(shape, rng, frac):
    n = ndi.gaussian_filter(rng.standard_normal(shape), sigma=rng.uniform(6, 20))
    return n > np.quantile(n, 1 - frac)


def c_thicken(b, rng):
    r = int(rng.integers(1, 3))
    region = np.ones_like(b) if rng.random() < 0.6 else smooth_region(b.shape, rng, rng.uniform(0.2, 0.7))
    return b | (ndi.binary_dilation(b, iterations=r) & region)


def c_thin(b, rng):
    region = np.ones_like(b) if rng.random() < 0.6 else smooth_region(b.shape, rng, rng.uniform(0.2, 0.7))
    return b & ~(b & ~ndi.binary_erosion(b) & region)


def c_delete(b, rng):
    lab, n = ndi.label(b)
    if n == 0:
        return b
    kill = rng.random(n + 1) < rng.uniform(0.2, 0.7); kill[0] = False
    return b & ~kill[lab]


def c_speckle(b, rng):
    out = b | (rng.random(b.shape) < 10 ** rng.uniform(-3, -1.7))
    if rng.random() < 0.5:
        out &= ~(rng.random(b.shape) < 10 ** rng.uniform(-2.5, -1.3))
    return out


def c_break(b, rng):
    return b & ~smooth_region(b.shape, rng, rng.uniform(0.03, 0.15))


def c_fake(b, rng):
    out = b.copy()
    yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]
    for _ in range(int(rng.integers(1, 3))):
        cy, cx, R, w = rng.integers(b.shape[0]), rng.integers(b.shape[1]), rng.uniform(5, 14), rng.uniform(1.5, 3.5)
        out |= np.abs(np.hypot(yy - cy, xx - cx) - R) < w / 2
    return out


def c_warp(b, rng):
    amp, s = rng.uniform(0.7, 2.5), rng.uniform(5, 15)
    dy = ndi.gaussian_filter(rng.standard_normal(b.shape), s); dx = ndi.gaussian_filter(rng.standard_normal(b.shape), s)
    dy *= amp / (dy.std() + 1e-8); dx *= amp / (dx.std() + 1e-8)
    yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]
    return ndi.map_coordinates(b.astype(np.uint8), [yy + dy, xx + dx], order=0, mode="nearest").astype(bool)


CORRUPTIONS = [c_thicken, c_thicken, c_thin, c_thin, c_delete, c_speckle, c_break, c_fake, c_warp]


def corrupt(b, rng):
    if rng.random() < P_CLEAN:
        return b.copy()
    out = b
    for _ in range(int(rng.integers(1, 3))):
        out = CORRUPTIONS[rng.integers(len(CORRUPTIONS))](out, rng)
    return out


def batch_maker(img, mask, roi, n_cand):
    def make_batch(rng):
        ims, labs, tgts = [], [], []
        for _ in range(BATCH):
            j = rng.integers(len(img))
            k = rng.integers(n_cand[roi[j]])                      # ANY candidate is a base label
            base = ((mask[j] >> k) & 1).astype(bool)
            cor = corrupt(base, rng)
            im, base, cor = augment(img[j].astype(np.float32), base, cor, rng=rng)
            ims.append(im); labs.append(cor.astype(np.float32)); tgts.append((cor != base).astype(np.float32))
        to = lambda a: torch.from_numpy(np.stack(a)).to(DEVICE)
        return to(ims)[:, None], to(labs)[:, None], to(tgts)
    return make_batch


# ============================================================================
def plot_example(rid, I, S, G, maps, z, names, true, R, path):
    lo, hi = np.percentile(I[z], [1, 99])
    order = np.argsort(R)
    rows = 3 if G is not None else 2
    fig, ax = plt.subplots(rows, len(S), figsize=(4 * len(S), 4 * rows))
    sl = np.s_[I.shape[1] // 4:3 * I.shape[1] // 4, I.shape[2] // 4:3 * I.shape[2] // 4]     # central zoom
    for c, k in enumerate(order):
        ax[0, c].imshow(I[z][sl], cmap="gray", vmin=lo, vmax=hi)
        ax[0, c].contour(S[k, z][sl], [0.5], colors="red", linewidths=0.7)
        ax[0, c].set_title(f"critic rank {c + 1}: {names[k]}\nR={R[k]:.0f}" + (f"  true Dice {true[k]:.3f}" if G is not None else ""))
        ax[1, c].imshow(maps[k][sl], cmap="magma", vmin=0, vmax=1); ax[1, c].set_title("critic p_θ (no ground truth)")
        if G is not None:
            ax[2, c].imshow(S[k, z][sl] != G[z][sl], cmap="gray"); ax[2, c].set_title("true error")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"{rid}, slice {z}: candidates ordered by the critic (best left)")
    fig.tight_layout(); fig.savefig(path, dpi=60); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CryoET_Synaptic_Vesicle")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--steps", type=int, default=N_STEPS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--weights", default=None, help="load a trained critic (e.g. models/critic_cryoet.pt) and only score")
    args = ap.parse_args()
    root = Path(args.data)
    out = Path(args.out) / "cryoet"; out.mkdir(parents=True, exist_ok=True)
    log = make_logger(out / "log.txt")
    rois = roi_ids(root)
    log(f"device {DEVICE}; {len(rois)} ROIs")

    if args.weights:                                  # use a trained critic: no cache, no training
        net = CriticUNet(1).to(DEVICE)
        net.load_state_dict(torch.load(args.weights, map_location=DEVICE)); net.eval()
        log(f"loaded critic from {args.weights}")
    else:
        img, mask, roi, n_cand = build_cache(root, rois, Path(args.cache) / f"cryoet_{root.name}_crops.npz",
                                             np.random.default_rng(0))
        net = train_critic(1, batch_maker(img, mask, roi, n_cand), 30 if args.smoke else args.steps, log)
        torch.save(net.state_dict(), out / "critic.pt")
        del img, mask

    rows = []
    smoke_rois = ([r for r in rois if gt_path(root, r)] or rois)[:1]
    for rid in smoke_rois if args.smoke else rois:
        t0 = time.time()
        I = load_image(root, rid); S = load_preds(root, rid)
        names = [Path(p).name for p in pred_paths(root, rid)]
        gp = gt_path(root, rid)
        G = tifffile.imread(gp) > 0 if gp else None
        z_show = int(np.argmax(S.any(0).sum((1, 2)))) if G is not None else None
        R, maps = score_volumes(net, I, S, keep_slice=z_show)
        cnt = S.sum(0)
        true = [dice(s, G) for s in S] if G is not None else [np.nan] * len(S)
        for k in range(len(S)):
            rows.append(dict(roi=rid, file=names[k], critic_R=R[k],
                             agreement=dice(S[k], (cnt - S[k]) >= (len(S) - 1) / 2),   # Dice to vote of the others
                             true_dice=true[k]))
        if G is not None:
            plot_example(rid, I, S, G, maps, z_show, names, true, R, out / f"example_{rid}.png")
        log(f"  scored {rid} ({time.time() - t0:.0f}s)")
        del I, S
    D = pd.DataFrame(rows)
    D.to_csv(out / ("scores_smoke.csv" if args.smoke else "scores.csv"), index=False)

    E = D[D.true_dice.notna()].assign(critic=lambda d: -d.critic_R)
    if len(E):
        log("\n=== Evaluation on the ROIs with ground truth (higher = better) ===")
        evaluate_ranking(E, "roi", ["critic", "agreement"], log)


if __name__ == "__main__":
    main()

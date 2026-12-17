r"""
critic_placenta.py  --  Self-supervised critic for the 3D placenta X-ray dataset
================================================================================

DATA:  <data>/image/<ROI>.tif (512³), <data>/segmentations/<ROI>_pred_*.tif
(binary tissue labels), optional <data>/sample_groundtruth/<ROI>_gt.tif (used
ONLY for evaluation).  Volumes are used at 2x downsampling (256³): the
structures are large, so shapes are kept and the 128-px crops see more context.

The critic works slice by slice; a candidate volume is scored by R = Σ_slices Σ_x p_θ.

CORRUPTIONS (mimic the error types seen among the candidates)
  erode      tissue eroded along its boundaries by 1-4 px    [drawn twice as often]
  dilate     tissue dilated by 1-3 px (so not only one direction is taught)
  holes      square / round holes punched out
  flipnoise  noisy flips of small blobs near tissue interfaces
  region     a large region removed (occasionally: a spurious large region)
  warp       smooth random displacement

Run:  python critic_placenta.py --data CryoET_Human_Placenta_2/Hackathon
      -> <out>/placenta/scores.csv (all ROIs), evaluation on ROIs with ground truth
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
from critic_cryoet import roi_ids, pred_paths, gt_path, smooth_region, c_warp

CROP = 128
N_CROPS_PER_ROI = 400
BATCH = 16
N_STEPS = 4000
P_CLEAN = 0.2


# ============================================================================
# Data (2x downsampled)
# ============================================================================
def down_mean(a):
    Z, H, W = (s // 2 * 2 for s in a.shape)
    a = a[:Z, :H, :W]
    return a.reshape(Z // 2, 2, H // 2, 2, W // 2, 2).mean((1, 3, 5), dtype=np.float32)


def load_image(root, rid):
    path = glob.glob(str(root / "image" / f"{rid}.tif*"))[0]
    im = down_mean(tifffile.imread(path).astype(np.float32))
    lo, hi = np.percentile(im[::2, ::4, ::4], [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def load_label(path):
    return down_mean(tifffile.imread(path) > 0) >= 0.5            # majority vote in each 2x2x2 block


def load_preds(root, rid):
    return np.stack([load_label(p) for p in pred_paths(root, rid)])


def build_cache(root, rois, cache, rng):
    if cache.exists():
        d = np.load(cache)
        return d["img"], d["mask"], d["roi"], d["n_cand"]
    imgs, masks, roi_idx, n_cand = [], [], [], []
    for r, rid in enumerate(rois):
        t0 = time.time()
        I = load_image(root, rid); S = load_preds(root, rid)
        n_cand.append(len(S))
        M = np.zeros(S.shape[1:], np.uint32)                       # bit k = candidate k
        for k in range(len(S)):
            M |= (S[k].astype(np.uint32) << k)
        Z, H, W = M.shape
        for _ in range(N_CROPS_PER_ROI):
            z, y0, x0 = rng.integers(Z), rng.integers(H - CROP + 1), rng.integers(W - CROP + 1)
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
# Corruptions of a binary tissue label (2D crop, bool)
# ============================================================================
def _region(b, rng):
    return np.ones_like(b) if rng.random() < 0.5 else smooth_region(b.shape, rng, rng.uniform(0.2, 0.7))


def c_erode(b, rng):
    r = int(rng.integers(1, 5))
    return b & ~(b & ~ndi.binary_erosion(b, iterations=r) & _region(b, rng))


def c_dilate(b, rng):
    r = int(rng.integers(1, 4))
    return b | (ndi.binary_dilation(b, iterations=r) & _region(b, rng))


def c_holes(b, rng):
    out = b.copy()
    yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]
    for _ in range(int(rng.integers(2, 12))):
        cy, cx, s = rng.integers(b.shape[0]), rng.integers(b.shape[1]), rng.uniform(2, 9)
        m = (np.maximum(np.abs(yy - cy), np.abs(xx - cx)) < s) if rng.random() < 0.5 else (np.hypot(yy - cy, xx - cx) < s)
        out[m] = False
    return out


def c_flipnoise(b, rng):
    band = ndi.binary_dilation(b, iterations=6) & ~ndi.binary_erosion(b, iterations=6)
    n = ndi.gaussian_filter(rng.standard_normal(b.shape), sigma=rng.uniform(1, 3))
    return b ^ (band & (n > np.quantile(n, 1 - rng.uniform(0.05, 0.25))))


def c_region(b, rng):
    out = b.copy()
    out[smooth_region(b.shape, rng, rng.uniform(0.1, 0.5))] = rng.random() < 0.15
    return out


CORRUPTIONS = [c_erode, c_erode, c_dilate, c_holes, c_flipnoise, c_region, c_warp]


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
    order = np.argsort(R)
    fig, ax = plt.subplots(3, len(S), figsize=(3.2 * len(S), 10))
    for c, k in enumerate(order):
        ax[0, c].imshow(I[z], cmap="gray"); ax[0, c].imshow(S[k, z], cmap="Greens", alpha=0.3)
        ax[0, c].set_title(f"rank {c + 1}: {names[k][-12:-4]}\nR={R[k]:.0f}  Dice {true[k]:.3f}", fontsize=9)
        ax[1, c].imshow(maps[k], cmap="magma", vmin=0, vmax=1); ax[1, c].set_title("critic p_θ", fontsize=9)
        ax[2, c].imshow(S[k, z] != G[z], cmap="gray"); ax[2, c].set_title("true error", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"{rid} slice {z} (2x downsampled): candidates ordered by the critic, best left")
    fig.tight_layout(); fig.savefig(path, dpi=55); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CryoET_Human_Placenta_2/Hackathon")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--steps", type=int, default=N_STEPS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--weights", default=None, help="load a trained critic (e.g. models/critic_placenta.pt) and only score")
    args = ap.parse_args()
    root = Path(args.data)
    out = Path(args.out) / "placenta"; out.mkdir(parents=True, exist_ok=True)
    log = make_logger(out / "log.txt")
    rois = roi_ids(root)
    log(f"device {DEVICE}; {len(rois)} ROIs")

    if args.weights:                                  # use a trained critic: no cache, no training
        net = CriticUNet(1).to(DEVICE)
        net.load_state_dict(torch.load(args.weights, map_location=DEVICE)); net.eval()
        log(f"loaded critic from {args.weights}")
    else:
        img, mask, roi, n_cand = build_cache(root, rois, Path(args.cache) / f"placenta_{root.name}_crops_ds2.npz",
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
        G = load_label(gp) if gp else None
        z_show = S.shape[1] // 2
        R, maps = score_volumes(net, I, S, keep_slice=z_show if G is not None else None, bs=32)
        cnt = S.sum(0)
        true = [dice(s, G) for s in S] if G is not None else [np.nan] * len(S)
        for k in range(len(S)):
            rows.append(dict(roi=rid, file=names[k], critic_R=R[k],
                             agreement=dice(S[k], (cnt - S[k]) >= (len(S) - 1) / 2),
                             true_dice=true[k]))
        if G is not None:
            plot_example(rid, I, S, G, maps, z_show, names, true, R, out / f"example_{rid}.png")
        log(f"  scored {rid} ({time.time() - t0:.0f}s)")
        del I, S
    D = pd.DataFrame(rows)
    D.to_csv(out / ("scores_smoke.csv" if args.smoke else "scores.csv"), index=False)

    E = D[D.true_dice.notna()].assign(critic=lambda d: -d.critic_R)
    if len(E):
        log("\n=== Evaluation on the ROIs with ground truth (Dice at 2x downsampling; higher = better) ===")
        evaluate_ranking(E, "roi", ["critic", "agreement"], log)


if __name__ == "__main__":
    main()

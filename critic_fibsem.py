r"""
critic_fibsem.py  --  Self-supervised critic for the 2D FIB-SEM lamella dataset
===============================================================================

DATA:  N images, 4 candidate label maps each (5 classes: background, GIS,
lamella, cracks/holes, vacuum), listed in data.csv (columns image_id, image,
label_A ... label_D).  key.csv (which slot is the proofread label) is OPTIONAL
and used ONLY for evaluation.  Images are used at 2x downsampling.

CORRUPTIONS (mimic the error types seen among the candidates)
  shift    local erosion / dilation of one class by 1-4 px   (boundary offsets; drawn twice as often)
  warp     smooth random displacement field, 1-5 px          (wobbly boundaries)
  blob     a random smooth blob of some class                (spurious regions)
  swap     relabel a blob-shaped part of one class           (fragmented regions)
  speckle  many tiny squares                                 (noise)
  thin     delete the thin cracks class                      (missed structures)

MODES
  python critic_fibsem.py --data DIR
        5-fold cross-validation over contiguous image blocks: every image is
        scored by a critic that never saw it.  Writes <out>/fibsem/scores.csv and,
        if key.csv exists, evaluates against the proofread labels.
  python critic_fibsem.py --data DIR --train_all
        train one critic on ALL images of DIR -> <out>/fibsem/critic_all.pt
  python critic_fibsem.py --apply_to NEW_DIR --weights models/critic_fibsem_all.pt
        score the images of NEW_DIR (same data.csv format) with a trained critic
        -> <out>/fibsem/scores_apply.csv  (without --weights: first trains on all of --data)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from skimage.segmentation import find_boundaries

from common import CriticUNet, DEVICE, train_critic, make_logger

LETTERS = list("ABCD")
N_CLASSES = 5
COLORS = ["#000000", "#e6a100", "#2a9d8f", "#e63946", "#4361ee"]
DOWNSAMPLE = 2
CROP = 256
BATCH = 8
N_STEPS = 5000
P_CLEAN = 0.2
P_BOUNDARY_CROP = 0.7
N_FOLDS = 5
GROSS = 0.95            # a label with macro Dice < 0.95 counts as a gross failure


# ============================================================================
# Data
# ============================================================================
def _normalise(im):
    """Robust [0,1] scaling by the 1st/99th percentiles (images mix uint8 / uint16)."""
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-8), 0, 1)


def _down_image(im, f):
    H, W = im.shape
    return im[:H - H % f, :W - W % f].reshape(H // f, f, W // f, f).mean(axis=(1, 3))


def load_dataset(root, cache_dir):
    """Returns ids, images (N,H,W) float32, labels (N,4,H,W) uint8, label paths (N,4),
    roles (N,4) or None (roles come from key.csv, evaluation only)."""
    root = Path(root)
    df = pd.read_csv(root / "data.csv").sort_values("image_id").reset_index(drop=True)
    roles = None
    if (root / "key.csv").exists():
        key = pd.read_csv(root / "key.csv")
        roles = df[["image_id"]].merge(key, on="image_id", validate="one_to_one")[LETTERS].to_numpy()
    paths = df[[f"label_{L}" for L in LETTERS]].to_numpy()
    cache = Path(cache_dir) / f"fibsem_{root.name}_ds{DOWNSAMPLE}.npz"
    if cache.exists():
        z = np.load(cache)
        return df.image_id.tolist(), z["images"], z["labels"], paths, roles
    print(f"building cache {cache} ...", flush=True)
    images, labels = [], []
    for _, row in df.iterrows():
        images.append(_down_image(_normalise(tifffile.imread(root / row["image"])), DOWNSAMPLE).astype(np.float32))
        labels.append(np.stack([tifffile.imread(root / row[f"label_{L}"])[::DOWNSAMPLE, ::DOWNSAMPLE]
                                for L in LETTERS]).astype(np.uint8))
    images, labels = np.stack(images), np.stack(labels)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, images=images, labels=labels)
    return df.image_id.tolist(), images, labels, paths, roles


def macro_dice(a, b, K=N_CLASSES):
    """Mean over classes present in a or b of  2|A_c ∩ B_c| / (|A_c| + |B_c|)."""
    C = np.bincount(a.ravel().astype(np.int64) * K + b.ravel(), minlength=K * K).reshape(K, K)
    size = C.sum(1) + C.sum(0)
    present = size > 0
    return float(np.mean(2 * np.diag(C)[present] / size[present]))


# ============================================================================
# Corruptions (numpy, on a crop)
# ============================================================================
def smooth_blob(shape, rng, area):
    noise = ndi.gaussian_filter(rng.standard_normal(shape), sigma=rng.uniform(3, 12))
    q = 1 - min(max(area / noise.size, 1e-4), 0.9)
    return noise > np.quantile(noise, q)


def fill_from_neighbours(lab, mask):
    """Replace pixels in mask by the class of the nearest pixel outside mask."""
    if not mask.any() or mask.all():
        return lab
    _, (iy, ix) = ndi.distance_transform_edt(mask, return_indices=True)
    out = lab.copy()
    out[mask] = lab[iy[mask], ix[mask]]
    return out


def c_shift(lab, rng):
    c = rng.choice(np.unique(lab))
    r = int(rng.integers(1, 5))
    region = np.ones(lab.shape, bool) if rng.random() < 0.3 else smooth_blob(lab.shape, rng, rng.uniform(0.1, 0.6) * lab.size)
    m = lab == c
    if rng.random() < 0.5:                                      # dilate class c
        grow = ndi.binary_dilation(m, iterations=r) & ~m & region
        out = lab.copy(); out[grow] = c
        return out
    shrink = m & ~ndi.binary_erosion(m, iterations=r) & region  # erode class c
    return fill_from_neighbours(lab, shrink) if shrink.sum() < m.sum() else lab


def c_warp(lab, rng):
    amp, s = rng.uniform(1, 5), rng.uniform(8, 30)
    dy = ndi.gaussian_filter(rng.standard_normal(lab.shape), s); dx = ndi.gaussian_filter(rng.standard_normal(lab.shape), s)
    dy *= amp / (dy.std() + 1e-8); dx *= amp / (dx.std() + 1e-8)
    yy, xx = np.meshgrid(np.arange(lab.shape[0]), np.arange(lab.shape[1]), indexing="ij")
    return ndi.map_coordinates(lab, [yy + dy, xx + dx], order=0, mode="nearest").astype(lab.dtype)


def c_blob(lab, rng):
    out = lab.copy()
    out[smooth_blob(lab.shape, rng, rng.uniform(30, 3000))] = rng.integers(N_CLASSES)
    return out


def c_swap(lab, rng):
    present = np.unique(lab)
    if len(present) < 2:
        return lab
    a, b = rng.choice(present, 2, replace=False)
    m = smooth_blob(lab.shape, rng, rng.uniform(100, 5000)) & (lab == a)
    out = lab.copy(); out[m] = b
    return out


def c_speckle(lab, rng):
    out = lab.copy()
    for _ in range(int(rng.integers(5, 40))):
        y, x = rng.integers(lab.shape[0]), rng.integers(lab.shape[1])
        r = int(rng.integers(1, 4))
        out[max(y - r, 0):y + r, max(x - r, 0):x + r] = rng.integers(N_CLASSES)
    return out


def c_thin(lab, rng):
    return fill_from_neighbours(lab, lab == 3) if (lab == 3).any() else c_shift(lab, rng)


CORRUPTIONS = [c_shift, c_shift, c_warp, c_blob, c_swap, c_speckle, c_thin]


def corrupt(lab, rng):
    if rng.random() < P_CLEAN:
        return lab.copy()
    out = lab
    for _ in range(int(rng.integers(1, 4))):
        out = CORRUPTIONS[rng.integers(len(CORRUPTIONS))](out, rng)
    return out


# ============================================================================
# Training / scoring
# ============================================================================
def onehot_t(lab):
    return F.one_hot(lab.long(), N_CLASSES).permute(0, 3, 1, 2).float()


def train_on(images, labels, idx, n_steps, log):
    """Train a critic using ALL 4 candidate labels of the images in idx as base labels."""
    bases = [(i, labels[i, k]) for i in idx for k in range(4)]
    bnd = [np.argwhere(find_boundaries(L, mode="inner")) for _, L in bases]
    H, W = images.shape[1:]

    def make_batch(rng):
        ims, labs, tgts = [], [], []
        for _ in range(BATCH):
            j = rng.integers(len(bases))
            i, L = bases[j]
            pts = bnd[j]
            if len(pts) and rng.random() < P_BOUNDARY_CROP:          # most crops centred on a boundary
                cy, cx = pts[rng.integers(len(pts))]
            else:
                cy, cx = rng.integers(H), rng.integers(W)
            y0 = int(np.clip(cy - CROP // 2, 0, H - CROP)); x0 = int(np.clip(cx - CROP // 2, 0, W - CROP))
            im = images[i, y0:y0 + CROP, x0:x0 + CROP]
            base = L[y0:y0 + CROP, x0:x0 + CROP]
            cor = corrupt(base, rng)
            if rng.random() < 0.5:
                im, base, cor = im[:, ::-1], base[:, ::-1], cor[:, ::-1]
            ims.append(np.ascontiguousarray(im)); labs.append(np.ascontiguousarray(cor))
            tgts.append((cor != base).astype(np.float32))
        to = lambda a, dt: torch.from_numpy(np.stack(a)).to(DEVICE, dt)
        return to(ims, torch.float32)[:, None], onehot_t(to(labs, torch.long)), to(tgts, torch.float32)

    return train_critic(N_CLASSES, make_batch, n_steps, log)


@torch.no_grad()
def critic_maps(net, image, labs):
    im = torch.from_numpy(image).to(DEVICE)[None, None].expand(len(labs), 1, -1, -1)
    return torch.sigmoid(net(im, onehot_t(torch.from_numpy(labs).to(DEVICE)))).cpu().numpy()


def plot_example(img_id, image, labs, maps, roles, quality, path):
    fig, ax = plt.subplots(3 if roles is not None else 2, 4, figsize=(22, 13 if roles is not None else 9))
    for k in range(4):
        title = f"{LETTERS[k]}  R = {maps[k].sum():.0f}"
        if roles is not None:
            title += f"\n{roles[k]}, true Dice {quality[k]:.3f}"
        ax[0, k].imshow(image, cmap="gray")
        ax[0, k].imshow(labs[k], cmap=ListedColormap(COLORS), vmin=0, vmax=N_CLASSES - 1, alpha=0.45, interpolation="nearest")
        ax[0, k].set_title(title)
        ax[1, k].imshow(maps[k], cmap="magma", vmin=0, vmax=1); ax[1, k].set_title("critic p_θ (no ground truth)")
        if roles is not None:
            ax[2, k].imshow(labs[k] != labs[list(roles).index("proofread")], cmap="gray"); ax[2, k].set_title("true error")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"{img_id}: self-supervised critic")
    fig.tight_layout(); fig.savefig(path, dpi=75); plt.close(fig)


def score_images(net, ids, images, labels, paths, roles, test_idx, fig_dir=None, fig_every=None):
    rows = []
    for n, i in enumerate(test_idx):
        maps = critic_maps(net, images[i], labels[i])
        votes = np.eye(N_CLASSES, dtype=np.float32)[labels[i]].sum(0)          # (H, W, K) class votes
        vote = votes.argmax(-1).astype(np.uint8)                               # majority vote of all 4
        q = None
        if roles is not None:
            pr = labels[i, list(roles[i]).index("proofread")]
            q = [macro_dice(labels[i, k], pr) for k in range(4)]
        for k in range(4):
            rows.append(dict(image_id=ids[i], slot=LETTERS[k], file=paths[i, k], critic_R=float(maps[k].sum()),
                             agreement=macro_dice(labels[i, k], vote),
                             role=roles[i, k] if roles is not None else None,
                             true_dice=q[k] if q is not None else np.nan))
        if fig_dir is not None and n == fig_every:
            plot_example(ids[i], images[i], labels[i], maps, None if roles is None else roles[i], q,
                         fig_dir / f"example_{ids[i]}.png")
    return rows


def evaluate(D, log):
    """Ground truth = proofread label (key.csv).  Scores: higher = better."""
    D = D.assign(critic=-D.critic_R)
    g = D.groupby("image_id").true_dice
    rnd = g.mean().mean()
    res = {}
    for col in ["critic", "agreement"]:
        pick = D.loc[D.groupby("image_id")[col].idxmax()]
        top1 = (pick.role == "proofread").mean()
        tau = D.groupby("image_id").apply(lambda h: h[col].corr(h.true_dice, method="kendall")).mean()
        m = D[D.role != "proofread"]
        res[col] = dict(pick_dice=pick.true_dice.mean(), gap_closed=(pick.true_dice.mean() - rnd) / (1 - rnd),
                        bad_pick=(pick.true_dice < GROSS).mean(), top1=top1, tau=tau,
                        fail_auc=roc_auc_score(m.true_dice < GROSS, -m[col]))
    log(pd.DataFrame(res).T.round(3).to_string())
    log(f"random pick {rnd:.3f}   perfect 1.000")


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cryoFib_Lamella_3", help="folder with data.csv (+ optional key.csv)")
    ap.add_argument("--apply_to", default=None, help="train on all of --data, score this folder")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--steps", type=int, default=N_STEPS)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the code")
    ap.add_argument("--train_all", action="store_true", help="train one critic on all images of --data and save it")
    ap.add_argument("--weights", default=None, help="trained critic to use with --apply_to (skips training)")
    args = ap.parse_args()
    out = Path(args.out) / "fibsem"; out.mkdir(parents=True, exist_ok=True)
    log = make_logger(out / "log.txt")
    steps = 30 if args.smoke else args.steps

    if args.apply_to and args.weights:                 # score new data with a trained critic
        net = CriticUNet(N_CLASSES).to(DEVICE)
        net.load_state_dict(torch.load(args.weights, map_location=DEVICE)); net.eval()
        log(f"loaded critic from {args.weights}")
    else:
        ids, images, labels, paths, roles = load_dataset(args.data, args.cache)
        log(f"device {DEVICE}; {len(ids)} images")

    if args.train_all or (args.apply_to and not args.weights):
        net = train_on(images, labels, np.arange(len(ids)), steps, log)
        torch.save(net.state_dict(), out / "critic_all.pt")
        log(f"saved {out / 'critic_all.pt'}")
        if not args.apply_to:
            return

    if args.apply_to:
        ids2, images2, labels2, paths2, roles2 = load_dataset(args.apply_to, args.cache)
        D = pd.DataFrame(score_images(net, ids2, images2, labels2, paths2, roles2, np.arange(len(ids2)),
                                      fig_dir=out, fig_every=len(ids2) // 2))
        D.to_csv(out / "scores_apply.csv", index=False)
        if roles2 is not None:
            evaluate(D, log)
        return

    rows = []
    folds = list(KFold(N_FOLDS, shuffle=False).split(np.arange(len(ids))))
    for f, (tr, te) in enumerate(folds[:1] if args.smoke else folds):
        log(f"\nfold {f}: {len(tr)} training images ({4 * len(tr)} base labels), {len(te)} test images")
        net = train_on(images, labels, tr, steps, log)
        rows += score_images(net, ids, images, labels, paths, roles, te, fig_dir=out, fig_every=len(te) // 2)
        if not args.smoke:
            torch.save(net.state_dict(), out / f"critic_fold{f}.pt")
    D = pd.DataFrame(rows)
    D.to_csv(out / ("scores_smoke.csv" if args.smoke else "scores.csv"), index=False)
    if roles is not None:
        log("\n=== Out-of-fold evaluation against the proofread labels ===")
        evaluate(D, log)


if __name__ == "__main__":
    main()

r"""
make_figures.py  --  Method figure for the write-up (no ground truth involved)
==============================================================================

One row per dataset, all on the same image crop:
  training : candidate u | corrupted u' = C(u) | answer key t = 1[u' != u] | critic output φ(I, u')
  ranking  : critic map on the real candidate ranked FIRST and LAST, with its score R

Needs the trained critics in <out>/ (from critic_fibsem.py, critic_cryoet.py,
critic_placenta.py).  Run from the folder containing the datasets:
    python make_figures.py [--out outputs] [--dest figures]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import KFold

from common import CriticUNet, DEVICE, score_volumes
import critic_fibsem as fib
import critic_cryoet as cry
import critic_placenta as pla

RED = ListedColormap(["#e63946"])


def load_net(path, n_ch):
    net = CriticUNet(n_ch).to(DEVICE)
    net.load_state_dict(torch.load(path, map_location=DEVICE))
    return net.eval()


@torch.no_grad()
def critic_on(net, im, lab, n_classes=None):
    """Critic map for one 2D image / label (label one-hot if n_classes is given)."""
    x = torch.from_numpy(np.ascontiguousarray(im, dtype=np.float32)).to(DEVICE)[None, None]
    l = torch.from_numpy(np.ascontiguousarray(lab)).to(DEVICE)[None]
    l = F.one_hot(l.long(), n_classes).permute(0, 3, 1, 2).float() if n_classes else l[:, None].float()
    return torch.sigmoid(net(x, l))[0].cpu().numpy()


def fibsem_row(out, img_id="img_0130", crop=256):
    ids, images, labels, paths, roles = fib.load_dataset("cryoFib_Lamella_3", "cache")
    i = ids.index(img_id)
    f = [f for f, (_, te) in enumerate(KFold(fib.N_FOLDS, shuffle=False).split(np.arange(len(ids)))) if i in te][0]
    net = load_net(out / "fibsem" / f"critic_fold{f}.pt", fib.N_CLASSES)
    maps = fib.critic_maps(net, images[i], labels[i])
    R = maps.sum((1, 2)); first, last = int(np.argmin(R)), int(np.argmax(R))
    y0, x0 = 40, 300                                             # lamella top edge, where candidates differ
    sl = np.s_[y0:y0 + crop, x0:x0 + crop]
    im, u = images[i][sl], labels[i, first][sl]
    rng = np.random.default_rng(3)
    u_c = fib.c_blob(fib.c_shift(u, rng), rng)
    cmap = ListedColormap(fib.COLORS)

    def show(ax, lab):
        ax.imshow(im, cmap="gray")
        ax.imshow(lab, cmap=cmap, vmin=0, vmax=fib.N_CLASSES - 1, alpha=0.4, interpolation="nearest")
    return dict(label="FIB-SEM", show=show, im=im, u=u, u_c=u_c,
                pred=critic_on(net, im, u_c, fib.N_CLASSES),
                first=maps[first][sl], last=maps[last][sl], R=(R[first], R[last]))


def volume_row(out, mod, sub, root, rid, label, centre, corruptions, seed, crop=128):
    root = Path(root)
    I = mod.load_image(root, rid); S = mod.load_preds(root, rid)
    z = int(np.argmax(S.any(0).sum((1, 2)))) if mod is cry else S.shape[1] // 2
    net = load_net(out / sub / "critic.pt", 1)
    R, maps = score_volumes(net, I, S, keep_slice=z)
    first, last = int(np.argmin(R)), int(np.argmax(R))
    if centre is None:                                           # centre of the labelled structures in this slice
        centre = np.argwhere(S[first, z]).mean(0).astype(int)
    H, W = I.shape[1:]
    y0 = int(np.clip(centre[0] - crop // 2, 0, H - crop)); x0 = int(np.clip(centre[1] - crop // 2, 0, W - crop))
    sl = np.s_[y0:y0 + crop, x0:x0 + crop]
    im, u = I[z][sl], S[first, z][sl]
    rng = np.random.default_rng(seed)
    u_c = u
    for c in corruptions:
        u_c = c(u_c, rng)
    lo, hi = np.percentile(im, [1, 99])

    def show(ax, lab):
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        ax.imshow(np.ma.masked_where(~lab, lab), cmap=RED, alpha=0.5, interpolation="nearest")
    return dict(label=label, show=show, im=im, u=u, u_c=u_c, pred=critic_on(net, im, u_c),
                first=maps[first][sl], last=maps[last][sl], R=(R[first], R[last]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dest", default="figures")
    args = ap.parse_args()
    out, dest = Path(args.out), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    rows = [fibsem_row(out),
            volume_row(out, cry, "cryoet", "CryoET_Synaptic_Vesicle", "CryoET020", "Cryo-ET",
                       None, [cry.c_delete, cry.c_thicken], seed=1),
            volume_row(out, pla, "placenta", "CryoET_Human_Placenta_2/Hackathon", "WL019", "Placenta",
                       (128, 128), [pla.c_holes, pla.c_erode], seed=2)]

    titles = ["candidate $u$", "corrupted $u'=C(u)$", "answer key $t$", r"critic $\varphi_\Theta(I,u')$",
              "ranked first", "ranked last"]
    fig, ax = plt.subplots(3, 6, figsize=(12, 6.9))
    for r, P in enumerate(rows):
        P["show"](ax[r, 0], P["u"])
        P["show"](ax[r, 1], P["u_c"])
        ax[r, 2].imshow(P["u_c"] != P["u"], cmap="gray")
        ax[r, 3].imshow(P["pred"], cmap="magma", vmin=0, vmax=1)
        ax[r, 4].imshow(P["first"], cmap="magma", vmin=0, vmax=1)
        ax[r, 5].imshow(P["last"], cmap="magma", vmin=0, vmax=1)
        for c in range(6):
            t = titles[c]
            if c >= 4:
                t += f", $R$ = {P['R'][c - 4]:,.0f}"
            ax[r, c].set_title(t, fontsize=8)
        ax[r, 0].set_ylabel(P["label"], fontsize=10)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    # separate training (left) from ranking (right)
    fig.text(0.36, 0.995, "Training (self-supervised)", ha="center", va="top", fontsize=11, weight="bold")
    fig.text(0.84, 0.995, "Ranking real candidates", ha="center", va="top", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965), w_pad=0.3, h_pad=1.4)
    line_x = (ax[0, 3].get_position().x1 + ax[0, 4].get_position().x0) / 2
    fig.add_artist(plt.Line2D([line_x, line_x], [0.02, 0.97], color="black", lw=1, ls="--"))
    fig.savefig(dest / "method.png", dpi=200)
    fig.savefig(dest / "method.pdf")
    print(f"saved {dest / 'method.png'}")


if __name__ == "__main__":
    main()

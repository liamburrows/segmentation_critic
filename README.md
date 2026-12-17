# Segmentation quality assessment without ground truth: a self-supervised critic

Code, trained models and results for challenge 1.8 of the 2026 ML for Microscopy Hackathon. The method ranks candidate segmentations of the same image or volume **without ground truth**, and produces a per-pixel map of where each candidate is probably wrong.

![method](figures/method.png)

## The idea

> Corrupt the candidate segmentations ourselves, so we know exactly where the damage is. Train a network to find that damage from the image. Then point the network at the real candidates and count how much "damage" it sees.

- **Critic:** a U-Net φ_Θ(x; I, u) that outputs, for every pixel x, the probability that label u is wrong there, given image I.
- **Training (no ground truth):**
  1. Take a candidate label u. All candidates are used, with no filtering.
  2. Damage a random crop with synthetic corruptions: u′ = C(u).
  3. Train with binary cross-entropy against the answer key t(x) = 1[u′(x) ≠ u(x)].
- **Why it works:** because the critic sees the image, it has to learn image–label consistency.
- **Score:** each real candidate v (never modified) gets R(v) = Σₓ φ_Θ(x; I, v), the expected number of wrong pixels. **Lowest R = best.** In 3D the critic is applied slice by slice and R is summed over the volume.
- **Review priority:** Priority_j = R_j\* / median_i R_i\*, where R_j\* is the score of image j's best candidate. Values above 1 mean even the best candidate looks worse than that of a typical image, so these are reviewed first. The critic map shows where to look.

The method is the same for every dataset. Only the corruption menu is tailored to the error types seen among each dataset's candidates (see the docstring of each `critic_*.py`).

## How the outputs answer the challenge

| Expected output | Where |
|---|---|
| Automated assessment without ground truth | the critic: `critic_fibsem.py`, `critic_cryoet.py`, `critic_placenta.py`, with trained weights in `models/` |
| Ranking of all predictions per image / tomogram | `results/*_ranking.csv`: single `file` column, best first within each image or ROI |
| Quality metrics and spatial maps | `results/*_scores.csv`: score `critic_R` per candidate (lower = better). Spatial maps: the critic map φ_Θ, shown in the example figures each script writes to `outputs/<dataset>/` |
| Strategy for prioritising expert review | `results/*_review_priority.csv`: images or ROIs ordered by priority, most urgent first |

## Repository contents

| Path | Contents |
|---|---|
| `common.py` | critic U-Net, training loop, slice-by-slice volume scoring, evaluation helpers |
| `critic_fibsem.py` | 2D FIB-SEM lamella (5 classes) |
| `critic_cryoet.py` | 3D cryo-ET synaptic vesicles (binary membranes) |
| `critic_placenta.py` | 3D placenta X-ray (binary tissue, 2× downsampled) |
| `make_submission.py` | ranking and review-priority CSVs from the scores |
| `make_figures.py` | the method figure |
| `models/` | trained critics: `critic_fibsem_all.pt` (trained on all 169 FIB-SEM images), `critic_cryoet.pt`, `critic_placenta.pt` |
| `results/` | the submitted rankings, review priorities and scores |

## Usage

```bash
pip install -r requirements.txt
```

Run from the folder containing the datasets. The paths below are the defaults; change them with `--data`.

**Score with the trained critics (no training needed):**
```bash
python critic_cryoet.py   --data CryoET_Synaptic_Vesicle            --weights models/critic_cryoet.pt
python critic_placenta.py --data CryoET_Human_Placenta_2/Hackathon  --weights models/critic_placenta.pt
python critic_fibsem.py   --apply_to NEW_FIBSEM_FOLDER              --weights models/critic_fibsem_all.pt
```
The FIB-SEM folder must use the same `data.csv` layout (columns `image_id, image, label_A ... label_D`). New 3D data must use the same `image/` and `segmentations/` layout.

**Train from scratch** (laptop GPU, RTX 4060):
```bash
python critic_cryoet.py   --data CryoET_Synaptic_Vesicle            # about 20 min
python critic_placenta.py --data CryoET_Human_Placenta_2/Hackathon  # about 25 min
python critic_fibsem.py   --data cryoFib_Lamella_3                  # 5-fold out-of-fold scores, about 1.5 h
python critic_fibsem.py   --data cryoFib_Lamella_3 --train_all      # one critic on all images, about 16 min
python make_submission.py                                           # -> submission/*.csv
```

- **Outputs:** `outputs/<dataset>/`, containing `scores.csv`, example figures (candidates ordered by the critic, with critic map and, where ground truth exists, true error) and the trained critic.
- **Ground truth** (FIB-SEM `key.csv`; 3D `sample_groundtruth/`) is used **only** to evaluate, if present.
- **Quick code check:** `--smoke` runs a tiny version of any script.
- **Reproducibility:** GPU non-determinism means retrained critics give slightly different scores.

## Training details
- **Input:** the image, normalised to [0, 1] by its 1st and 99th percentiles, plus the candidate label: one-hot (5 channels) for FIB-SEM, one binary channel for 3D.
- **Resolution:** FIB-SEM at 2× downsampling (512×768); placenta at 2× downsampling in 3D (256³); cryo-ET at full resolution.
- **Crops:** 256×256 for FIB-SEM, 128×128 for 3D (2D slices at a random depth).
- **Corruptions:** 1–3 random operations per crop for FIB-SEM, 1–2 for 3D; 20% of crops left uncorrupted.
- **Network:** a 4-level U-Net (32–256 channels, batch norm).
- **Optimiser:** AdamW (weight decay 1e-4) with a one-cycle learning-rate schedule (max 1e-3).
- **Batches and iterations:** batch 8 and 5000 iterations for FIB-SEM; batch 16 and 4000 iterations for 3D. BCE positive weight 4.
- **FIB-SEM evaluation:** 5-fold out-of-fold scores (contiguous image blocks). The 3D critics are trained on the candidates of all volumes; no ground truth is used.

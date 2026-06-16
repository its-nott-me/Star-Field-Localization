# Star-Field Localization

**Given a photo of the night sky, where is the camera pointing?**

This project builds a synthetic celestial imaging pipeline from scratch and uses it to compare four fundamentally different approaches to camera-pointing estimation — the core problem behind spacecraft star trackers and astronomical plate-solvers (e.g. Astrometry.net) — from classical geometric pattern matching to a custom permutation-invariant deep learning model.

## Results

| Stage | Approach | Mean error | <5° | <10° |
|---|---|---|---|---|
| 2 | Classical triangle hashing (clean sky) | **0.04°** | 100.0% | 100.0% |
| 3 | + sensor noise (σ=1px) + geometric verification | 30.1° (median 0°) | 65.0% | 67.4% |
| 4 | CNN classifier (648 sky cells) | 67.5° | 19.3% | 22.7% |
| 5 | CNN + 360° rotation augmentation | 80.1° (collapse) | 3.5% | 7.3% |
| 6 | Contrastive embedding retrieval (NT-Xent + TTA) | 87.6° | 0.5% | 2.0% |
| 7 | **Set Transformer, continuous pointing regression** | **7.8°** (median 5.4°) | 47.5% | 77.5% |

A few things worth noting before you dive in:

- Classical geometric hashing — the same family of algorithm (the "Pyramid algorithm") used in real spacecraft star trackers — wins by a wide margin. That's expected, not a failure of the other methods.
- The naive deep learning approaches (Stages 4–6) underperform badly, and this project doesn't hand-wave that away. Two controlled experiments pin down exactly why: standard CNNs aren't rotation-invariant (Stage 5), and forcing a continuous geometry problem into 648 discrete classes punishes two nearly-identical sky positions as if they were on opposite sides of the sky.
- Reformulating the problem — operating on the *set* of detected stars instead of raw pixels, predicting a *continuous* pointing vector instead of a class — closes most of that gap. Stage 7 takes the best neural result from ~80° down to 7.8° mean error through four attributable architecture iterations.

## The Problem

A camera looking at the night sky captures a small patch of stars. Given only that image, the goal is to recover exactly where the camera was pointed, expressed as Right Ascension and Declination (RA/Dec) — the sky's equivalent of longitude and latitude. This is the "lost-in-space" problem: no prior information about orientation, just the stars themselves.

Collecting millions of real labeled sky photos is impractical, so this project builds a physically-grounded simulator instead: a real star catalog, projected through a virtual camera with realistic optics and sensor noise, producing an effectively infinite supply of perfectly-labeled training data.

## What's Inside

1. **Synthetic sky generator** — catalog → 3D celestial sphere → camera rotation → perspective projection → rendered image with Gaussian PSFs and sensor noise.
2. **Classical triangle hashing** — rotation/scale/translation-invariant geometric pattern matching, the same family of approach used in operational star trackers.
3. **Noise robustness + geometric verification** — a two-stage pipeline (vote → verify) that degrades gracefully under realistic detector noise.
4. **CNN classifier** — a direct image-to-sky-cell baseline.
5. **Rotation invariance experiment** — a controlled ablation showing standard CNNs collapse under camera roll.
6. **Contrastive embedding retrieval** — deep metric learning (NT-Xent/InfoNCE) for image-to-sky retrieval, including a multi-round debugging arc around training collapse.
7. **Set Transformer regression** — the final approach: stars as an unordered set, a continuous pointing vector as output, trained with a loss that directly minimizes angular error.

## Tech Stack

Python, PyTorch, NumPy, SciPy, Pandas, Matplotlib. Built and run on Kaggle (GPU).

## Getting Started

1. Open `star_field_localization.ipynb` in Kaggle (GPU runtime recommended).
2. Upload a Yale Bright Star Catalog CSV (`yale_bright_star_catalog_v5.csv`). The catalog is not included in this repo — source it from your preferred astronomical catalog provider.
3. Run all cells top to bottom. Total runtime is roughly 1.5–2 hours; Stages 6 and 7 are the slow ones (model training).

## Repo Structure

```
.
├── star_field_localization.ipynb   # the full project, Stages 1-7
├── README.md
└── (catalog CSV goes here — not committed)
```

## Key Engineering Decisions

- **Great-circle angular distance, not classification accuracy, as the evaluation metric.** Cell-identity accuracy is actively misleading here: two nearly-adjacent sky cells can be scored as a complete miss even though the true error is a fraction of a degree.
- **NT-Xent (InfoNCE) instead of triplet loss for Stage 6.** Triplet loss collapsed repeatedly across six different negative-sampling strategies (random, hard, semi-hard) — the single-negative-per-anchor structure could always eventually be "solved" regardless of which negative was chosen. NT-Xent's many-negatives-at-once formulation fixed the collapse outright.
- **Stars as an unordered set, not image pixels, for Stage 7.** A permutation-invariant Set Transformer regresses a continuous unit pointing vector directly from detected star coordinates and magnitudes, sidestepping both the CNN's lack of rotation invariance and the discrete-class boundary problem in one move.

## Limitations & Future Work

- Fully synthetic — no validation against real telescope or camera images.
- Predicts (RA, Dec) only; camera roll is not modeled (matching the simpler "lost-in-space, no roll" baseline used throughout for a fair comparison).
- A single fixed field-of-view and sensor noise model.
- The most promising next step: use the Set Transformer as a fast candidate-narrowing front end, with classical triangle-hash verification confirming the final answer — closer to how modern plate-solvers and star trackers are increasingly structured.

## Acknowledgments

Star catalog data from the Yale Bright Star Catalog (BSC5).

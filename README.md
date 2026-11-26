# ML Assignment 3: MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

Kalpana Yadav, Roll No. M24MA2005

Repository: https://github.com/kalpana2302/ML_Assignment_3
Report: `report/M24MA2005_ML_ASGN3.pdf` (CVPR-style, 8 pages)

## Setup

- Dataset: CIFAR-10 (downloaded automatically by torchvision into `data/`).
- Split: stratified 45,000 train / 5,000 validation from the 50,000 training images.
  The random seed is the digits of the roll number M24MA2005, i.e. `242005`.
- The official 10,000-image test set is used only after all choices are fixed.
- No pretrained models, external data or automatic architecture search.

## Repository layout

```
src/
  utils.py       data split, normalisation, permutations, ECE, seeding
  models.py      MLPs, CNN, convolutional autoencoder
  run_q1.py      Q1: MLP comparison (a) and memorisation study (b)
  run_q2.py      Q2: CNN vs MLP, pixel shuffle, patch shuffle
  run_q3.py      Q3: autoencoders, denoising, linear probes
  run_q4.py      Q4 (bonus): SVM sweep, hard pairs, clustering
scripts/
  make_figures.py   builds all figures from the logs
logs/
  q1_results.json ... q4_results.json   final results used in the report
  q3_visual_samples.npz, q4_visual_samples.npz   images for the figures
figures/ , report/figures/   the 8 report figures (PDF and PNG)
report/          the report (PDF)
M24MA2005_Q1234.ipynb   notebook that writes the scripts above and runs them
requirements.txt
```

`data/` and `checkpoints/` are not in the repository (the data is downloaded
automatically and checkpoints are re-created by the scripts).

## How to reproduce

Run from the project root, in this order (later steps load earlier checkpoints):

```bash
pip install -r requirements.txt
python src/run_q1.py
python src/run_q2.py       # reuses MLP-Opt from Q1(a)
python src/run_q3.py       # reuses CNN-Clean from Q2(a)
python src/run_q4.py       # reuses the DAE encoder from Q3(b)
python scripts/make_figures.py
```

Alternatively run the notebook `M24MA2005_Q1234.ipynb` from top to bottom.
All seeds are 242005.

## Main results (official test set)

| Experiment | Result |
|---|---|
| Q1(a) MLP-Plain / Opt / Reg / Aug | 52.43 / 53.37 / 56.09 / 59.23 % |
| Q1(b) 40% label noise, early stop vs final epoch | 48.01 % vs 36.25 % |
| Q2 MLP, clean / pixel shuffle / patch shuffle | 53.37 / 53.06 / 52.56 % |
| Q2 CNN, clean / pixel shuffle / patch shuffle | 86.98 / 50.23 / 75.54 % |
| Q3(b) fixed CNN: noisy / clean-AE repaired / DAE repaired | 11.82 / 41.88 / 50.50 % |
| Q3(c) linear probe: AE d=32 / 128 / 512 / DAE d=512 | 33.9 / 39.0 / 46.0 / 51.1 % |
| Q4(a) SVM, RBF, C=10, on DAE features (5k train subset) | 49.20 % |
| Q4(c) KMeans K=6: ARI / NMI / Hungarian accuracy | 0.056 / 0.099 / 20.9 % |

All results are from a single run (seed 242005). Full tables, figures and
interpretation are in the report.

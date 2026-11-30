# AIP202TC Machine Learning — Coursework 1

Three end-to-end machine-learning problems solved in Python: designing a minimal classifier from scratch, handling class imbalance in both classification and regression, and finding the global minimum of a continuous surface fitted from scattered observations.

All results below are the values produced by the notebooks in this repository.

| | Problem | Type | Headline result |
|---|---|---|---|
| **Q1** | Design the simplest classifier for a ring-shaped 2D dataset | Classification | 2-parameter rule, **test accuracy 0.8323 / F1 0.7705** |
| **Q2** | Imbalance in classification and in regression | Classification + Regression | Recall **0.45 → 0.59** with SMOTE; rare-region MAE **5347 → 3282** with SMOGN |
| **Q3** | Lowest point of a lake from 2,165 noisy samples | Surface fitting + Optimisation | Minimum at **(71.87, 28.13), z = -17.149**, versus observed best -13.313 |

---

## Repository layout

```
.
├── data/            Dataset1.csv, Dataset2.csv, Dataset3.csv
├── notebooks/       Q1.ipynb, Q2.ipynb, Q3.ipynb   (executed, outputs included)
├── figures/         Figures used in the reports
├── results/         Machine-readable results (JSON / CSV) used by the figures
├── requirements.txt
└── README.md
```

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
jupyter lab notebooks/
```

Each notebook runs top to bottom and regenerates every number and figure quoted here and in `results/`.

---

## Q1 — Exploring the data and designing a classifier

**Dataset.** 668 samples, two continuous features `x, y`, binary label (423 / 245).

**What the data looks like.** The classes are not linearly separable and their means nearly coincide, so no linear model can work. Class 1 is concentrated in a *ring* around the origin: the positive share is 3.6 % for 0.6 ≤ r < 0.7, 91.7 % for 0.8 ≤ r < 0.9, and 10.4 % for 1.0 ≤ r < 1.1. Two radial thresholds are needed — one decision boundary cannot enclose a band.

**Model.** With `q = x² + y²`, predict class 1 when `a < q < b`:

```
ŷ = 1  if  a < x² + y² < b,   else 0
```

Two parameters, no regularisation. Fitted thresholds `a = 0.61597`, `b = 1.00322` (radii 0.7848 and 1.0016), minimising 0-1 loss on a stratified 75/25 split (501 train / 167 test). The search sorts the training `q` values and counts errors with prefix sums, replacing the naive O(n²) enumeration of all threshold pairs.

**Model comparison** (5-fold CV inside the 501 training samples only):

| Model | Size | CV accuracy | CV F1 |
|---|---|---|---|
| **Annulus (mine)** | **2 thresholds** | **0.8803 ± 0.0303** | **0.8300** |
| Logistic regression | 3 coefficients | 0.6327 ± 0.0039 | 0.0000 |
| Quadratic logistic | 6 coefficients | 0.6307 ± 0.0015 | 0.0000 |
| Decision tree (depth 2) | ≤ 4 leaves | 0.6607 ± 0.0203 | 0.2476 |
| k-NN (k = 15) | stores training set | 0.7564 ± 0.0577 | 0.6817 |

Logistic variants return F1 = 0 — they never identify a positive sample. The annulus wins with the smallest model.

**Held-out test (167 samples).** Accuracy **0.8323**, precision = recall = F1 **0.7705**, confusion matrix `[[92, 14], [14, 47]]`. Always predicting class 0 gives 0.6347 accuracy and F1 = 0; the annulus cuts test errors from 61 to 28. Bootstrap 95 % CI: accuracy [0.7725, 0.8862], F1 [0.6852, 0.8457].

**Where it fails.** Errors concentrate at the boundaries: 18 of the 28 errors lie within 0.05 in radius of a fitted threshold (error rate 34.6 %, vs 7.7 % for 0.05–0.10). The model cannot express angular structure or isolated outliers.

---

## Q2 — Imbalance in classification and regression

**Dataset.** 2,200 used vehicles, 6 numeric features, two targets: `premium_vehicle` (12 % positive) and `selling_price_usd`. Data quality: 385 missing cells across 359 rows, plus extreme values handled with explicit rules rather than silent deletion.

**Classification.** Random forest baseline (selected over logistic regression, decision tree and k-NN by CV F1):

| | Accuracy | Balanced acc. | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline | 0.9036 | 0.7097 | 0.4545 | 0.6383 | 0.5310 | 0.8855 |
| **+ SMOTE** | 0.9018 | **0.7676** | **0.5909** | 0.5909 | **0.5909** | 0.8902 |

Plain accuracy barely moves while recall improves by 13 points — the point of the exercise: accuracy hides minority-class failure. The F1 gain is reported with a bootstrap interval ([-0.018, 0.145]) rather than as a bare improvement, because it is not significant on this split.

**Regression.** A linear baseline has overall R² = 0.56, but in the sparsely sampled high-price region R² = **-5.48** with MAE 5,347 — the model is worse than predicting the mean exactly where it matters. SMOGN (multiplier 6) cuts rare-region MAE to **3,282** (≈39 %) at the cost of overall RMSE rising 3,546 → 3,827: a documented trade-off, not a free win.

---

## Q3 — Finding the lowest point of a lake

**Data.** 2,165 noisy observations of `z = f(x, y)` on a grid with holes.

**Approach.** Fit a smooth surface (kernel ridge with RBF kernel, bandwidth selected by CV), then minimise the fitted surface with 179 multi-start local searches to avoid local minima.

| Method | Estimated min z | Location | Fit quality |
|---|---|---|---|
| **Kernel ridge (RBF)** | **-17.149** | (71.87, 28.13) | CV RMSE 0.0031 |
| Gaussian dip (local check) | -17.222 | (71.86, 28.14) | shell residual sd 0.0006 |
| Local quadratic (h = 4) | -15.292 | (71.80, 28.23) | local curvature |
| k-NN (k = 5) | -13.313 | (77.58, 29.20) | CV RMSE 0.2598 |
| Polynomial (deg 8) | -9.396 | (71.94, 28.11) | CV RMSE 0.8049 |

The lowest *observed* sample is z = -13.313 at (77.58, 29.20); the fitted surface places a basin at **z = -17.149, (71.87, 28.13)**, which the sparse sampling never hit. A second basin sits at -9.227, 5.8 units away — the multi-start search converges to two distinct minima out of 179 start points, so the result is not an artefact of one initial guess.

**Validation.** Random CV RMSE 0.0031; *blocked* CV (spatially held-out regions, the honest test for a surface interpolated in space) RMSE 0.105. Bootstrap over samples gives z ∈ [-17.154, -17.128] (sd 0.0074), so the location is stable to ±0.1 % while the residual uncertainty is dominated by sampling density, not by the optimiser.

---

## Notes

* Coursework for AIP202TC Machine Learning (Xi'an Jiaotong-Liverpool University, 2026).
* `results/*.json` holds every number quoted in this README; regenerate with the notebooks.
* Figures in `figures/` are produced by the notebooks, not edited by hand.

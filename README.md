# Beyond AUROC: Probability Calibration, Selective Prediction, and Covariate Shift in Tabular Machine Learning

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-702D43)](https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(14%20pages)-28211E)](paper/paper.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-12%2C360%20Eval%20Runs-009E73)](data/processed/experiment_runs.csv)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Profile-4285F4)](https://scholar.google.com/citations?user=VQpqvJ4AAAAJ&hl=en)

**Author:** Mbesa Lephoto, BSc Information Technology (Software Engineering), Eduvos, Johannesburg, South Africa (`con-1522995-q3g8@vossie.net`)  
**Research Period:** September to December 2026 (3 months)

---

## Overview

Tabular machine learning systems consume predicted probabilities for risk thresholding, selective abstention, and conformal prediction sets, yet standard leaderboards evaluate rank discrimination (AUROC) almost exclusively. This study runs a disjoint **55/10/7.5/7.5/20** (`Train / Val / Recalibration / Conformal / Test`) empirical audit across **12 OpenML binary benchmarks** (`66,002` rows used; `11` continuous benchmarks supporting Gaussian numeric noise and natural feature-tail shift), **6 model families** (`L2-LR`, `RF`, `ET`, `HistGBDT`, `XGBoost` with validation early stopping, and a PyTorch `TabResNet`), **5 stratified seeds** (`42..46`), and **4 post-hoc calibrators** (`Unadjusted`, `Temperature`, `Platt`, `Isotonic`), yielding **12,360 evaluation runs**.

* **Interactive Project Page:** [https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/](https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/)
* **Full Preprint PDF:** [paper/paper.pdf](paper/paper.pdf) (`14` pages, [LaTeX source](paper/paper.tex), [BibTeX](paper/references.bib))

---

## Key Empirical Findings

| Dimension | Core Result | Scope |
|---|---|---|
| **ID Discrimination vs. Calibration** | Higher AUROC strongly tracks lower ECE-15 (**Spearman `rho = -0.6439`, `p < 1e-12`**; `-0.8212` temperature-scaled). **XGBoost** (`0.8957` AUROC, `0.0390` ECE, `0.2958` NLL) anchors the Pareto frontier. | `12` benchmarks (`360` ID folds) |
| **Post-Hoc Recalibration Collapse** | ID calibrators differ significantly (Friedman `p = 0.0203` ECE, `p = 1.1e-4` NLL). Under shift, **ECE gains erode** (`Miss 30%: p = 0.407`, `Tail OOD: p = 0.664`, `Noise 1.0: p = 0.039` favoring Unadjusted), while **NLL diverges sharply** (all `p < 3e-4`). | `4` calibrators (`12,360` runs) |
| **Isotonic Boundary Saturation** | Isotonic Regression saturates near 0/1 on **34.78% of ID** and **34.92% of Tail OOD** predictions, pushing Tail OOD NLL from `0.4415` to **`0.6677`** (`q_BH = 1.5e-44`) and `Noise 1.5` NLL to **`1.3642`**. | `330` Tail OOD & `360` ID folds |
| **Natural Feature-Tail Inversion** | **TabResNet** reverses its fifth-place ID ranking to lead all 6 families on extreme feature tails (**AUROC `0.8880`**, **ECE `0.0925`**, **NLL `0.3809`** unadjusted). `adult` shows the steepest shift (`+0.2151` ECE). | `11` continuous Tail OOD sets |
| **Conformal Coverage & Bias** | Disjoint split conformal 90% coverage drops from **`91.40%` (ID)** to **`86.63%` (Tail OOD)**, **`85.36%` (Miss 30%)**, and **`78.11%` (Noise 1.0)**. Bagged trees stay underconfident on tails; boosted trees swing overconfident under noise. | `6` models (Temperature scaled) |
| **Clustered OLS Predictors** | Dataset-clustered OLS (`G = 12, df = 11`) explains **`41.5%`** of variance in `Delta ECE` and **`31.0%`** in `Delta NLL`. Noise severity (`q_BH = 0.0099`) and missingness rate (`q_BH = 0.0446`) significantly drive `Delta ECE`. | Clustered OLS across shifted folds |

---

## Visual Highlights

| Calibrator Collapse Under Shift (Figure 2) | Natural Feature-Tail Shift & NLL Heatmap (Figure 3) |
|---|---|
| ![Calibrator Shift Curves](results/figures/fig2_calibrator_shift_curves.png) | ![Natural Feature-Tail Shift](results/figures/fig3_natural_tail_shift.png) |

---

## Repository Structure

```text
tabular-calibration-shift-audit/
|-- src/
|   |-- 01_run_experiments.py   # Fetch 12 OpenML datasets and run 12,360 disjoint evaluations
|   |-- 02_analyze_results.py   # Friedman/Wilcoxon tests, dataset-clustered OLS, and 8 CSV tables
|   |-- 03_generate_figures.py  # Generate 6 color PNG + PDF figures
|-- data/processed/
|   |-- dataset_summary.csv     # 12 OpenML benchmark metadata summary
|   |-- experiment_runs.csv     # 11,040 ID, numeric-noise, and missingness evaluation rows
|   |-- tail_shift_runs.csv     # 1,320 natural feature-tail OOD evaluation rows
|   |-- reliability_bins.csv    # Binned reliability curves
|   |-- risk_coverage_curves.csv# Selective risk-coverage points
|-- results/
|   |-- metrics.json            # Full machine-readable statistical summary
|   |-- tables/                 # 8 CSV summary tables (Tables 1-7 + HC3 predictors)
|   |-- figures/                # 6 empirical figures (300 DPI PNG + vector PDF)
|-- paper/                      # paper.pdf, paper.tex, references.bib
|-- docs/                       # Static GitHub Pages website (index.html, app.js, styles.css, data.json)
|-- CITATION.cff
|-- requirements.txt
```

---

## Reproduction

```bash
pip install -r requirements.txt
python src/01_run_experiments.py
python src/02_analyze_results.py
python src/03_generate_figures.py
```

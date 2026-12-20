# Beyond AUROC: Probability Calibration, Selective Prediction, and Covariate Shift in Tabular Machine Learning

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-702D43)](https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(14%20pages)-28211E)](paper/paper.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-12%2C840%20Eval%20Runs-009E73)](data/processed/experiment_runs.csv)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Profile-4285F4)](https://scholar.google.com/citations?user=VQpqvJ4AAAAJ&hl=en)

**Author:** Mbesa Lephoto, BSc Information Technology (Software Engineering), Eduvos, Johannesburg, South Africa (`con-1522995-q3g8@vossie.net`)

---

## Overview

Tabular machine learning systems consume predicted probabilities for risk thresholding, selective abstention, and conformal prediction sets, yet standard leaderboards evaluate rank discrimination (AUROC) almost exclusively. This study runs a leak-free empirical audit across **12 OpenML binary benchmarks** (`66,002` rows used; `11` continuous benchmarks supporting natural feature-tail shift), **6 model families** (`L2-LR`, `RF`, `ET`, `HistGBDT`, `XGBoost`, and a PyTorch `TabResNet`), **5 stratified seeds** (`42..46`), and **4 post-hoc calibrators** (`Unadjusted`, `Temperature`, `Platt`, `Isotonic`), yielding **12,840 evaluation runs**.

* **Interactive Project Page:** [https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/](https://ilikeapplesandbananas.github.io/tabular-calibration-shift-audit/)
* **Full Preprint PDF:** [paper/paper.pdf](paper/paper.pdf) (`14` pages, [LaTeX source](paper/paper.tex), [BibTeX](paper/references.bib))

---

## Key Empirical Findings

| Dimension | Core Result | Scope |
|---|---|---|
| **ID Discrimination vs. Calibration** | Higher AUROC strongly tracks lower ECE-15 (**Spearman `rho = -0.6599`, `p < 1e-12`**; `-0.831` temperature-scaled). **RF** (`0.8954`) and **HistGBDT** (`0.8925`, `ECE 0.0394`) anchor the Pareto frontier. | `12` benchmarks (`360` ID folds) |
| **Post-Hoc Recalibration Collapse** | ID calibrators differ significantly (Friedman `p < 1e-5`). Under shift, **ECE differences vanish** (`Noise 1.0: p = 0.615`, `Miss 30%: p = 0.552`, `Tail OOD: p = 0.301`), while **NLL diverges sharply** (all `p < 1e-4`). | `4` calibrators (`12,840` runs) |
| **Isotonic Boundary Saturation** | Isotonic Regression saturates near 0/1 on **29.66% of ID** and **27.04% of Tail OOD** predictions, pushing Tail OOD NLL from `0.4426` to **`0.5990`** (`q_BH < 1e-33`) and `Noise 1.5` NLL to **`1.1794`**. | `330` Tail OOD & `360` ID folds |
| **Natural Feature-Tail Inversion** | **TabResNet** reverses its fifth-place ID ranking to lead all 6 families on extreme feature tails (**AUROC `0.8880`**, **ECE `0.0925`**, **NLL `0.3809`** unadjusted). `adult` shows the steepest shift (`+0.2136` ECE). | `11` continuous Tail OOD sets |
| **Conformal Coverage & Bias** | Split conformal 90% coverage drops from **`90.89%` (ID)** to **`85.92%` (Tail OOD)**, **`84.71%` (Miss 30%)**, and **`78.48%` (Noise 1.0)**. Bagged trees stay underconfident on tails; boosted trees swing overconfident (`> +0.13`) under noise. | `6` models (Temperature scaled) |
| **HC3 Predictors of Shift Error** | Robust OLS explains **`33.6%`** of variance in `Delta ECE` and **`27.5%`** in `Delta NLL`. `ET` cushions both metrics relative to `L2-LR`, while all 3 post-hoc calibrators increase `Delta NLL` under shift. | HC3 OLS across shifted folds |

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
|   |-- 01_run_experiments.py   # Fetch 12 OpenML datasets and run 12,840 leak-free evaluations
|   |-- 02_analyze_results.py   # Friedman/Wilcoxon tests, HC3 OLS, and 8 summary CSV tables
|   |-- 03_generate_figures.py  # Generate 6 color PNG + PDF figures
|   |-- 04_build_paper.py       # Compile references.bib, paper.tex, and paper.pdf
|   |-- 05_verify_paper.py      # Verify citations, figures, and metrics consistency
|   |-- 06_build_site.py        # Build static GitHub Pages website in docs/
|-- data/processed/
|   |-- dataset_summary.csv     # 12 OpenML benchmark metadata summary
|   |-- experiment_runs.csv     # 11,520 ID, noise, and missingness evaluation rows
|   |-- tail_shift_runs.csv     # 1,320 natural feature-tail OOD evaluation rows
|   |-- reliability_bins.csv    # Binned reliability curves
|   |-- risk_coverage_curves.csv# Selective risk-coverage points
|-- results/
|   |-- metrics.json            # Full machine-readable statistical summary
|   |-- tables/                 # 8 CSV summary tables (Tables 1-7 + HC3 predictors)
|   |-- figures/                # 6 empirical figures (300 DPI PNG + vector PDF)
|-- paper/                      # paper.pdf, paper.tex, references.bib, fonts/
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
python src/04_build_paper.py
python src/05_verify_paper.py
python src/06_build_site.py
```

---

## Citation

```bibtex
@misc{lephoto2026beyondauroc,
  title={Beyond AUROC: An Empirical Audit of Probability Calibration, Selective Prediction, and Post-Hoc Recalibration Under Covariate Shift in Tabular Machine Learning},
  author={Lephoto, Mbesa},
  year={2026},
  month={December},
  institution={Eduvos, Johannesburg, South Africa},
  url={https://github.com/ilikeapplesandbananas/tabular-calibration-shift-audit}
}
```

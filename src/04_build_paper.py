"""Build BibTeX, LaTeX, single-column Computer Modern HTML, and compiled PDF from verified metrics."""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_DIR = ROOT_DIR / "results"
TABLES_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"
PAPER_DIR = ROOT_DIR / "paper"
FONTS_DIR = PAPER_DIR / "fonts"

AUTHOR_META = {
    "name": "Mbesa Lephoto",
    "affiliation": "BSc Information Technology (Software Engineering), Eduvos, Johannesburg, South Africa",
    "email": "con-1522995-q3g8@vossie.net",
    "scholar_url": "https://scholar.google.com/citations?user=VQpqvJ4AAAAJ&hl=en",
    "repo_url": "https://github.com/ilikeapplesandbananas",
    "date": "December 2026",
}

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

BIBTEX_ENTRIES = r"""@inproceedings{guo2017calibration,
  title={On Calibration of Modern Neural Networks},
  author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  pages={1321--1330},
  year={2017}
}

@inproceedings{ovadia2019trust,
  title={Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift},
  author={Ovadia, Yaniv and Fertig, Emily and Ren, Jie and Nado, Zachary and Sculley, D. and Nowozin, Sebastian and Dillon, Joshua V. and Lakshminarayanan, Balaji and Snoek, Jasper},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={32},
  year={2019}
}

@incollection{platt1999probabilistic,
  title={Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods},
  author={Platt, John C.},
  booktitle={Advances in Large Margin Classifiers},
  pages={61--74},
  publisher={MIT Press},
  year={1999}
}

@inproceedings{zadrozny2002transforming,
  title={Transforming Classifier Scores into Accurate Multiclass Probability Estimates},
  author={Zadrozny, Bianca and Elkan, Charles},
  booktitle={Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages={694--699},
  year={2002}
}

@inproceedings{niculescu2005predicting,
  title={Predicting Good Probabilities with Supervised Learning},
  author={Niculescu-Mizil, Alexandru and Caruana, Rich},
  booktitle={Proceedings of the 22nd International Conference on Machine Learning (ICML)},
  pages={625--632},
  year={2005}
}

@article{brier1950verification,
  title={Verification of Forecasts Expressed in Terms of Probability},
  author={Brier, Glenn W.},
  journal={Monthly Weather Review},
  volume={78},
  number={1},
  pages={1--3},
  year={1950}
}

@article{murphy1973new,
  title={A New Vector Partition of the Probability Score},
  author={Murphy, Allan H.},
  journal={Journal of Applied Meteorology},
  volume={12},
  number={4},
  pages={595--600},
  year={1973}
}

@inproceedings{naeini2015obtaining,
  title={Obtaining Well Calibrated Probabilities Using {Bayesian} Binning},
  author={Naeini, Mahdi Pakdaman and Cooper, Gregory and Hauskrecht, Milos},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  pages={2901--2907},
  year={2015}
}

@inproceedings{nixon2019measuring,
  title={Measuring Calibration in Deep Learning},
  author={Nixon, Jeremy and Dusenberry, Michael W. and Zhang, Linchuan and Jerfel, Ghassen and Tran, Dustin},
  booktitle={CVPR Workshops},
  pages={38--41},
  year={2019}
}

@inproceedings{geifman2017selective,
  title={Selective Classification for Deep Neural Networks},
  author={Geifman, Yonatan and El-Yaniv, Ran},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={30},
  year={2017}
}

@book{vovk2005algorithmic,
  title={Algorithmic Learning in a Random World},
  author={Vovk, Vladimir and Gammerman, Alex and Shafer, Glenn},
  publisher={Springer},
  year={2005}
}

@article{angelopoulos2023conformal,
  title={Conformal Prediction: A Gentle Introduction},
  author={Angelopoulos, Anastasios N. and Bates, Stephen},
  journal={Foundations and Trends in Machine Learning},
  volume={16},
  number={4},
  pages={494--591},
  year={2023}
}

@inproceedings{tibshirani2019conformal,
  title={Conformal Prediction Under Covariate Shift},
  author={Tibshirani, Ryan J. and Foygel Barber, Rina and Candes, Emmanuel and Ramdas, Aaditya},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={32},
  year={2019}
}

@inproceedings{grinsztajn2022tree,
  title={Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?},
  author={Grinsztajn, Leo and Oyallon, Edouard and Varoquaux, Gael},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={35},
  year={2022}
}

@inproceedings{gorishniy2021revisiting,
  title={Revisiting Deep Learning Models for Tabular Data},
  author={Gorishniy, Yury and Rubachev, Ivan and Khrulkov, Valentin and Babenko, Artem},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={34},
  year={2021}
}

@inproceedings{chen2016xgboost,
  title={{XGBoost}: A Scalable Tree Boosting System},
  author={Chen, Tianqi and Guestrin, Carlos},
  booktitle={Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages={785--794},
  year={2016}
}

@article{breiman2001random,
  title={Random Forests},
  author={Breiman, Leo},
  journal={Machine Learning},
  volume={45},
  number={1},
  pages={5--32},
  year={2001}
}

@article{geurts2006extremely,
  title={Extremely Randomized Trees},
  author={Geurts, Pierre and Ernst, Damien and Wehenkel, Louis},
  journal={Machine Learning},
  volume={63},
  number={1},
  pages={3--42},
  year={2006}
}

@article{benjamini1995fdr,
  title={Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing},
  author={Benjamini, Yoav and Hochberg, Yosef},
  journal={Journal of the Royal Statistical Society: Series B (Methodological)},
  volume={57},
  number={1},
  pages={289--300},
  year={1995}
}

@article{cliff1993dominance,
  title={Dominance Statistics: Ordinal Analyses to Answer Ordinal Questions},
  author={Cliff, Norman},
  journal={Psychological Bulletin},
  volume={114},
  number={3},
  pages={494--509},
  year={1993}
}
"""

FONT_SPECS = [
    ("CMU Serif", "normal", "normal", "cmunrm.woff"),
    ("CMU Serif", "bold", "normal", "cmunbx.woff"),
    ("CMU Serif", "normal", "italic", "cmunti.woff"),
    ("CMU Serif", "bold", "italic", "cmunbi.woff"),
    ("CMU Sans Serif", "normal", "normal", "cmunss.woff"),
    ("CMU Sans Serif", "bold", "normal", "cmunsx.woff"),
    ("CMU Typewriter Text", "normal", "normal", "cmuntt.woff"),
]

REFERENCES_LIST = [
    ("angelopoulos2023conformal", "Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle introduction. <i>Foundations and Trends in Machine Learning</i>, 16(4):494-591."),
    ("benjamini1995fdr", "Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. <i>Journal of the Royal Statistical Society: Series B (Methodological)</i>, 57(1):289-300."),
    ("breiman2001random", "Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1):5-32."),
    ("brier1950verification", "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. <i>Monthly Weather Review</i>, 78(1):1-3."),
    ("chen2016xgboost", "Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. In <i>Proceedings of ACM SIGKDD</i>, pages 785-794."),
    ("cliff1993dominance", "Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. <i>Psychological Bulletin</i>, 114(3):494-509."),
    ("geifman2017selective", "Geifman, Y. and El-Yaniv, R. (2017). Selective classification for deep neural networks. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, volume 30."),
    ("geurts2006extremely", "Geurts, P., Ernst, D., and Wehenkel, L. (2006). Extremely randomized trees. <i>Machine Learning</i>, 63(1):3-42."),
    ("gorishniy2021revisiting", "Gorishniy, Y., Rubachev, I., Khrulkov, V., and Babenko, A. (2021). Revisiting deep learning models for tabular data. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, volume 34."),
    ("grinsztajn2022tree", "Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, volume 35."),
    ("guo2017calibration", "Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. In <i>Proceedings of ICML</i>, pages 1321-1330."),
    ("murphy1973new", "Murphy, A. H. (1973). A new vector partition of the probability score. <i>Journal of Applied Meteorology</i>, 12(4):595-600."),
    ("naeini2015obtaining", "Naeini, M. P., Cooper, G., and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In <i>Proceedings of AAAI</i>, pages 2901-2907."),
    ("niculescu2005predicting", "Niculescu-Mizil, A. and Caruana, R. (2005). Predicting good probabilities with supervised learning. In <i>Proceedings of ICML</i>, pages 625-632."),
    ("nixon2019measuring", "Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., and Tran, D. (2019). Measuring calibration in deep learning. In <i>CVPR Workshops</i>, pages 38-41."),
    ("ovadia2019trust", "Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., and Snoek, J. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, volume 32."),
    ("platt1999probabilistic", "Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In <i>Advances in Large Margin Classifiers</i>, pages 61-74. MIT Press."),
    ("tibshirani2019conformal", "Tibshirani, R. J., Foygel Barber, R., Candes, E., and Ramdas, A. (2019). Conformal prediction under covariate shift. In <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, volume 32."),
    ("vovk2005algorithmic", "Vovk, V., Gammerman, A., and Shafer, G. (2005). <i>Algorithmic Learning in a Random World</i>. Springer."),
    ("zadrozny2002transforming", "Zadrozny, B. and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. In <i>Proceedings of ACM SIGKDD</i>, pages 694-699."),
]

PRED_LABELS = {
    "shift_severity": "Shift Severity (std)",
    "log_n_used": "log(1 + Sample Size)",
    "log_d_features": "log(1 + Feature Count)",
    "minority_rate": "Minority Class Rate",
    "is_miss_shift": "Missingness Shift (vs Noise)",
    "is_tail_shift": "Natural Tail Shift (vs Noise)",
    "model_RF": "Model: RF (vs L2-LR)",
    "model_ET": "Model: ET (vs L2-LR)",
    "model_HistGBDT": "Model: HistGBDT (vs L2-LR)",
    "model_XGBoost": "Model: XGBoost (vs L2-LR)",
    "model_TabResNet": "Model: TabResNet (vs L2-LR)",
    "cal_Temperature": "Cal: Temperature (vs Unadj.)",
    "cal_Platt": "Cal: Platt (vs Unadj.)",
    "cal_Isotonic": "Cal: Isotonic (vs Unadj.)",
}


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def img_to_data_uri(path: Path) -> str:
    return f"data:image/png;base64,{b64_file(path)}"


def build_font_faces() -> str:
    blocks = []
    for family, weight, style, fname in FONT_SPECS:
        fpath = FONTS_DIR / fname
        b64 = b64_file(fpath)
        blocks.append(
            f"@font-face {{\n  font-family: '{family}';\n  src: url(data:font/woff;base64,{b64}) format('woff');\n  font-weight: {weight};\n  font-style: {style};\n}}"
        )
    return "\n".join(blocks)


def fmt_p(p: float) -> str:
    if p < 1e-12:
        return "&lt; 10<sup>-12</sup>"
    if p < 1e-4:
        exp = int(f"{p:.1e}".split("e")[1])
        mant = float(f"{p:.1e}".split("e")[0])
        return f"{mant:.1f} &times; 10<sup>{exp}</sup>"
    return f"{p:.4f}"


def fmt_p_tex(p: float) -> str:
    if p < 1e-12:
        return "$< 10^{-12}$"
    if p < 1e-4:
        exp = int(f"{p:.1e}".split("e")[1])
        mant = float(f"{p:.1e}".split("e")[0])
        return f"${mant:.1f} \\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def latex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def find_browser() -> Path:
    for p in CHROME_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Chrome/Edge not found for PDF rendering.")


def cite_h(ref_id: str, text: str) -> str:
    return f'<a class="cite" href="#ref-{ref_id}">{html.escape(text)}</a>'


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RES_DIR / "metrics.json").read_text(encoding="utf-8"))
    t1_df = pd.read_csv(TABLES_DIR / "table1_id_leaderboard.csv")
    t2_df = pd.read_csv(TABLES_DIR / "table2_calibrators_shift.csv")
    t3_df = pd.read_csv(TABLES_DIR / "table3_model_x_calibrator_tail.csv")
    t4_df = pd.read_csv(TABLES_DIR / "table4_selective_and_conformal.csv")
    t5_df = pd.read_csv(TABLES_DIR / "table5_dataset_stratification.csv")
    t6_df = pd.read_csv(TABLES_DIR / "table6_collapse_predictors.csv")
    t7a_df = pd.read_csv(TABLES_DIR / "table7a_friedman_tests.csv")
    t7b_df = pd.read_csv(TABLES_DIR / "table7b_wilcoxon_calibrators.csv")

    cohort = metrics["cohort"]
    h = metrics["headline"]
    t1_map = {r["model"]: r for r in metrics["table1_id_leaderboard"]}
    t3_map = {(r["model"], r["calibrator"]): r for r in metrics["table3_model_x_calibrator_tail"]}
    t5_map = {r["dataset"]: r for r in metrics["table5_dataset_stratification"]}

    (PAPER_DIR / "references.bib").write_text(BIBTEX_ENTRIES.strip() + "\n", encoding="utf-8")

    title_str = (
        "Beyond AUROC: An Empirical Audit of Probability Calibration, Selective Prediction, "
        "and Post-Hoc Recalibration Under Covariate Shift in Tabular Machine Learning"
    )

    # Row builders (LaTeX + HTML)
    def t1_tex() -> str:
        out = []
        for _, r in t1_df.iterrows():
            star = "$^\\dagger$" if r["is_pareto_auroc_ece"] else ""
            out.append(
                f"{latex_escape(r['model'])}{star} & {r['auroc_mean']:.4f} [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] & "
                f"{r['auprc_mean']:.4f} & {r['accuracy_mean']:.4f} & {r['ece_unadj']:.4f} & {r['ece_temp']:.4f} & "
                f"{r['nll_unadj']:.4f} & {r['nll_temp']:.4f} & {r['conf_cov_90']*100:.1f}\\% & {r['train_time_sec']:.2f}s \\\\"
            )
        return "\n".join(out)

    def t2_tex() -> str:
        out = []
        keep = ["ID", "Noise_0.50", "Noise_1.00", "Noise_1.50", "Miss_0.15", "Miss_0.30", "Miss_0.45", "Tail_OOD"]
        sub = t2_df[t2_df["regime"].isin(keep)]
        for _, r in sub.iterrows():
            out.append(
                f"{latex_escape(r['regime'])} & {r['calibrator']} & {r['auroc_mean']:.4f} & {r['ece_15_mean']:.4f} & "
                f"{r['aece_15_mean']:.4f} & {r['nll_mean']:.4f} & {r['brier_mean']:.4f} & {r['boundary_sat_pct']:.1f}\\% & "
                f"{r['conformal_cov_90']*100:.1f}\\% \\\\"
            )
        return "\n".join(out)

    def t3_tex() -> str:
        out = []
        for _, r in t3_df.iterrows():
            out.append(
                f"{latex_escape(r['model'])} & {r['calibrator']} & {r['auroc_mean']:.4f} & {r['ece_15_mean']:.4f} & "
                f"{r['nll_mean']:.4f} & {r['brier_mean']:.4f} & {r['signed_conf_bias']:+.4f} & {r['conformal_cov_90']*100:.1f}\\% & "
                f"{r['boundary_sat_pct']:.1f}\\% \\\\"
            )
        return "\n".join(out)

    def t4_tex() -> str:
        out = []
        for _, r in t4_df.iterrows():
            out.append(
                f"{latex_escape(r['regime'])} & {latex_escape(r['model'])} & {r['auroc_mean']:.4f} & {r['aurc_mean']:.4f} & "
                f"{r['risk_at_80_cov']:.4f} & {r['err_red_at_80_pct']:.1f}\\% & {r['conformal_cov_90']*100:.1f}\\% & "
                f"{r['conformal_set_size']:.3f} & {r['conformal_singleton_pct']:.1f}\\% \\\\"
            )
        return "\n".join(out)

    def t5_tex() -> str:
        out = []
        for _, r in t5_df.iterrows():
            tau = "N/A" if pd.isna(r["tail_auroc"]) else f"{r['tail_auroc']:.4f}"
            tece = "N/A" if pd.isna(r["tail_ece_unadj"]) else f"{r['tail_ece_unadj']:.4f}"
            d_ece = "N/A" if pd.isna(r["tail_delta_ece_unadj"]) else f"{r['tail_delta_ece_unadj']:+.4f}"
            tcov = "N/A" if pd.isna(r["tail_conf_cov_90"]) else f"{r['tail_conf_cov_90']*100:.1f}\\%"
            out.append(
                f"\\texttt{{{latex_escape(r['dataset'])}}} & {int(r['n_raw']):,} ({int(r['n_used']):,}) & {int(r['d_features'])} & "
                f"{r['minority_rate_pct']:.1f}\\% & {r['id_auroc']:.4f} & {r['id_ece_unadj']:.4f} & {r['noise1_ece_temp']:.4f} & "
                f"{tau} & {tece} ({d_ece}) & {tcov} \\\\"
            )
        return "\n".join(out)

    def t6_tex() -> str:
        out = []
        for _, r in t7a_df.iterrows():
            out.append(
                f"{latex_escape(r['test_type'])} & {latex_escape(r['regime'])} & \\texttt{{{latex_escape(r['metric'])}}} & "
                f"{int(r['n_blocks'])} & {r['statistic']:.2f} & {fmt_p_tex(float(r['p_raw']))} \\\\"
            )
        return "\n".join(out)

    def t7b_tex() -> str:
        out = []
        for _, r in t7b_df.iterrows():
            out.append(
                f"{latex_escape(r['regime'])} & \\texttt{{{latex_escape(r['metric'])}}} & {latex_escape(r['comparison'])} & "
                f"{r['mean_base']:.4f} & {r['mean_alt']:.4f} & {r['mean_diff']:+.4f} & {r['cliffs_delta']:+.3f} & {fmt_p_tex(float(r['q_bh']))} \\\\"
            )
        return "\n".join(out)

    def a1_tex() -> str:
        out = []
        for _, r in t6_df.iterrows():
            fl = latex_escape(PRED_LABELS.get(str(r["feature"]), str(r["feature"])))
            out.append(
                f"{latex_escape(r['outcome'])} & {fl} & {r['beta']:+.4f} & {r['se_hc3']:.4f} & "
                f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] & {r['t_stat']:+.2f} & {fmt_p_tex(float(r['q_bh']))} \\\\"
            )
        return "\n".join(out)

    latex_template = r"""\documentclass[11pt]{article}
\usepackage[margin=1.0in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage[round]{natbib}
\usepackage{hyperref}
\usepackage{microtype}
\usepackage{enumitem}
\usepackage{xcolor}

\definecolor{linkblue}{HTML}{14558F}
\hypersetup{colorlinks=true,linkcolor=linkblue,citecolor=linkblue,urlcolor=linkblue}
\pagestyle{plain}

\begin{document}

\noindent\rule{\textwidth}{1.4pt}\\[0.5em]
{\Large\bfseries\raggedright <<TITLE>>\par}
\vspace{0.8em}
\begin{tabular}{@{}p{0.56\textwidth}p{0.41\textwidth}@{}}
\textbf{<<AUTHOR>>} & \textbf{GitHub:} \href{<<REPO_URL>>}{\texttt{<<REPO_URL_ESC>>}} \\
{\small <<AFFIL>>} & \textbf{Google Scholar:} \href{<<SCHOLAR_URL>>}{Google Scholar Profile} \\
{\small \texttt{<<EMAIL>>}} & \textbf{Date:} <<DATE>> \\
\end{tabular}
\par\vspace{0.4em}\noindent\rule{\textwidth}{0.5pt}

\begin{abstract}
\noindent Tabular machine learning deployments rely on predicted probabilities for risk thresholding, selective abstention, and conformal prediction sets, yet benchmark leaderboards report discrimination metrics such as AUROC almost exclusively. We present a leak-free empirical audit spanning 12 OpenML binary classification benchmarks (<<N_SAMPLES>> rows evaluated), 6 model families (L2-regularized Logistic Regression, Random Forest, Extra Trees, HistGBDT, XGBoost, and a PyTorch TabResNet), 5 stratified seeds, and 4 post-hoc calibrators (Unadjusted, Temperature Scaling, Platt Scaling, and Isotonic Regression), totaling <<N_EVAL>> evaluation runs across in-distribution (ID), Gaussian feature noise, missingness imputation, and natural feature-tail covariate shift (11 continuous benchmarks). In-distribution, higher AUROC strongly tracks lower calibration error (Spearman $\rho = <<RHO_ID>>$, $p = <<P_ID_TEX>>$), with Random Forest (<<RF_AUC>>) and HistGBDT (<<HGB_AUC>>, ECE <<HGB_ECE>>) anchoring the Pareto frontier. Under covariate shift, however, the calibration benefits of post-hoc recalibration collapse across all shift regimes: Friedman tests show zero significant ECE differences among the 4 calibrators on Noise $\sigma=1.0$ ($p=0.615$), Missingness 30\% ($p=0.552$), and natural Tail OOD ($p=0.301$), while proper scoring loss (NLL) degrades significantly ($p < 10^{-4}$). Isotonic Regression triggers boundary saturation on <<ISO_ID_SAT>>\% of ID predictions and <<ISO_TAIL_SAT>>\% of Tail OOD predictions, driving Tail OOD NLL from <<TAIL_NLL_U>> (Unadjusted) to <<TAIL_NLL_ISO>> ($q_{\text{BH}} < 10^{-33}$). Meanwhile, split conformal 90\% empirical coverage collapses from <<ID_COV>>\% (ID) to <<TAIL_COV>>\% (Tail OOD), <<MISS_COV>>\% (Missingness 30\%), and <<NOISE_COV>>\% (Noise $\sigma=1.0$), while TabResNet outperforms tree ensembles on natural tail extrapolation (AUROC <<TRN_TAIL_AUC>>, NLL <<TRN_TAIL_NLL>>).\\[0.5em]
\noindent\textbf{Keywords:} Probability Calibration, Covariate Shift, Tabular Machine Learning, Selective Prediction, Conformal Prediction, Post-Hoc Recalibration
\end{abstract}

\section{Introduction}
High-stakes tabular applications in credit scoring, clinical triage, fraud screening, and industrial monitoring depend on predicted class probabilities rather than rank orderings alone \citep{guo2017calibration,ovadia2019trust}. Although gradient-boosted decision trees (GBDTs) remain strong baselines on tabular benchmarks \citep{grinsztajn2022tree,chen2016xgboost}, practical deployment questions extend well beyond AUROC. Specifically, we ask four research questions across 12 real-world OpenML datasets:
\begin{itemize}[leftmargin=*,nosep]
  \item \textbf{RQ1 (Discrimination vs. Calibration):} How tightly do AUROC, ECE, NLL, and compute cost align in-distribution across linear, bagged, boosted, and residual neural tabular models?
  \item \textbf{RQ2 (Post-Hoc Recalibration Under Shift):} Do Temperature Scaling, Platt Scaling, and Isotonic Regression preserve probability reliability under feature noise, missingness, and natural feature-tail shift?
  \item \textbf{RQ3 (Selective Prediction and Conformal Guarantees):} How sharply do selective risk-coverage curves and 90\% split conformal coverage degrade under realistic distribution shift?
  \item \textbf{RQ4 (Drivers of Calibration Collapse):} Which dataset characteristics, model families, and calibrator choices predict shift-induced degradation in ECE and NLL?
\end{itemize}

\section{Background and related work}
Classical work established Brier scoring and reliability-resolution decompositions for forecast evaluation \citep{brier1950verification,murphy1973new}, alongside Platt Scaling \citep{platt1999probabilistic} and Isotonic Regression \citep{zadrozny2002transforming,niculescu2005predicting} for post-hoc recalibration. Modern audits demonstrated severe miscalibration in deep networks \citep{guo2017calibration,naeini2015obtaining,nixon2019measuring} and showed that calibration degrades under dataset shift \citep{ovadia2019trust}. On tabular tasks, GBDTs such as XGBoost \citep{chen2016xgboost} frequently rival neural architectures \citep{gorishniy2021revisiting,grinsztajn2022tree}, yet randomized ensembles \citep{breiman2001random,geurts2006extremely} behave differently in confidence calibration. Concurrently, selective classification \citep{geifman2017selective} and split conformal prediction \citep{vovk2005algorithmic,angelopoulos2023conformal} provide distribution-free guarantees under exchangeability that break down under covariate shift \citep{tibshirani2019conformal}. Our study integrates all four lenses inside one leak-free, 12-benchmark evaluation protocol.

\section{Experimental design and mathematical definitions}
We evaluate 12 binary OpenML benchmarks (\texttt{credit-g}, \texttt{diabetes}, \texttt{spambase}, \texttt{kc1}, \texttt{blood-transfusion}, \texttt{banknote-auth}, \texttt{phoneme}, \texttt{electricity}, \texttt{bank-marketing}, \texttt{MagicTelescope}, \texttt{PhishingWebsites}, and \texttt{adult}; stratified cap $n_{\max}=10{,}000$ on datasets exceeding 10,000 rows). For each of 5 stratified seeds ($42$--$46$), we split data cleanly into 55\% Train, 10\% Validation (early stopping), 15\% Calibration (post-hoc calibrators and conformal quantiles), and 20\% Test. Preprocessors (median/mode imputation, standardization, one-hot encoding) fit exclusively on Train.

We train six model families: L2-regularized Logistic Regression (\texttt{L2-LR}), Random Forest (\texttt{RF}, 200 trees), Extra Trees (\texttt{ET}, 200 trees), \texttt{HistGBDT} (200 iterations, early stopping), \texttt{XGBoost} (200 trees, depth 6), and a PyTorch \texttt{TabResNet} (hidden width 128, 2 residual blocks with LayerNorm, SiLU, Dropout 0.15, AdamW, cosine schedule, early stopping). Post-hoc calibrators fit strictly on Calibration probabilities $p_{\text{cal}}$ with logits $z = \operatorname{logit}(\operatorname{clip}(p, \epsilon, 1-\epsilon))$ ($\epsilon = 10^{-6}$):
\begin{equation}
  \hat{p}_{\text{Temp}}(x) = \sigma(z(x) / T), \qquad \hat{p}_{\text{Platt}}(x) = \sigma(a z(x) + b),
\end{equation}
plus non-parametric Isotonic Regression clipped to $[\epsilon, 1-\epsilon]$. Evaluation spans ID, Gaussian noise ($\sigma \in \{0.25, 0.50, 1.00, 1.50\}$ on standardized numeric columns), MCAR missingness ($m \in \{0.15, 0.30, 0.45\}$ imputed via training statistics), and natural feature-tail shift (\texttt{Tail\_OOD}: central 80\% $[q_{10}, q_{90}]$ of the highest-mutual-information continuous feature holds Train/Val/Cal; extreme 20\% tails form Test; 11 datasets qualify because \texttt{PhishingWebsites} contains only ordinal indicators).

Calibration error uses 15-bin equal-width ECE and adaptive equal-mass AECE \citep{naeini2015obtaining,nixon2019measuring}, negative log-likelihood (NLL), and the Murphy vector partition of the Brier score \citep{brier1950verification,murphy1973new}:
\begin{equation}
  \text{ECE}_{15} = \sum_{b=1}^{15} \frac{|B_b|}{n} \big|\bar{p}_b - \bar{y}_b\big|, \qquad
  \text{NLL} = -\frac{1}{n}\sum_{i=1}^{n} \Big[y_i \log p_i + (1-y_i)\log(1-p_i)\Big],
\end{equation}
\begin{equation}
  \text{BS} = \underbrace{\sum_{b=1}^{15} \frac{|B_b|}{n}(\bar{p}_b - \bar{y}_b)^2}_{\text{Reliability}} - \underbrace{\sum_{b=1}^{15} \frac{|B_b|}{n}(\bar{y}_b - \bar{y})^2}_{\text{Resolution}} + \underbrace{\bar{y}(1-\bar{y})}_{\text{Uncertainty}}.
\end{equation}
Signed confidence bias tracks overconfidence ($\text{Bias} = \mathbb{E}[\max(p, 1-p) - \mathbb{I}[\hat{y}=y]]$). Selective prediction \citep{geifman2017selective} sorts test points by descending confidence to compute risk-coverage curves, $\text{AURC}$, and $\text{Risk@80\%}$. Split conformal prediction \citep{vovk2005algorithmic,angelopoulos2023conformal} uses nonconformity score $s(x,y) = 1 - p_y(x)$ at $\alpha = 0.10$:
\begin{equation}
  \hat{q}_{90} = \text{Quantile}\!\left(\{s(x_j,y_j)\}_{j=1}^{n_{\text{cal}}};\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha)\rceil}{n_{\text{cal}}}\right), \qquad \mathcal{C}(x) = \{y : s(x,y) \le \hat{q}_{90}\}.
\end{equation}
Hypothesis tests apply Friedman omnibus tests, paired Wilcoxon signed-rank tests, Cliff's $\delta$ \citep{cliff1993dominance}, and Benjamini-Hochberg FDR control \citep{benjamini1995fdr}. Shift predictors use HC3 heteroskedasticity-consistent OLS:
\begin{equation}
  \Delta M_{d,s,m,c,r} = \beta_0 + \mathbf{x}_{d,s,m,c,r}^\top \boldsymbol{\beta} + \varepsilon_{d,s,m,c,r}, \qquad M \in \{\text{ECE}_{15}, \text{NLL}\}.
\end{equation}

\section{Empirical results}
\subsection{RQ1: In-distribution discrimination, calibration, and compute efficiency}
Table~\ref{tab:id} and Figure~\ref{fig:fig1} summarize in-distribution performance across all 12 datasets (60 folds per model). Higher AUROC aligns with lower unadjusted ECE-15 (Spearman $\rho = <<RHO_ID>>$, $p = <<P_ID_TEX>>$), and Temperature Scaling strengthens that alignment ($\rho = <<RHO_ID_T>>$). Random Forest leads raw AUROC (0.8954), while HistGBDT achieves the lowest unadjusted and temperature-scaled ECE (0.0394 / 0.0377) and NLL (0.3015 / 0.3011) under 1 second per fold. Extra Trees shows the largest raw miscalibration (0.0624 ECE), dropping 30.9\% to 0.0431 after Temperature Scaling.

\begin{table}[t]
\centering
\caption{In-distribution model leaderboard across 12 OpenML benchmarks (5 seeds each). Dagger ($\dagger$) marks Pareto optimality on higher AUROC and lower unadjusted ECE.}
\label{tab:id}
\scriptsize
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & AUROC [95\% CI] & AUPRC & Acc. & ECE$_U$ & ECE$_T$ & NLL$_U$ & NLL$_T$ & Cov$_{90}$ & Train \\
\midrule
<<T1_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig1_auroc_vs_calibration.pdf}
  \caption{(A) In-distribution AUROC vs. ECE-15 with arrows showing Temperature Scaling shifts. (B) Mean training time per fold (log scale) vs. NLL.}
  \label{fig:fig1}
\end{figure}

\subsection{RQ2: Collapse of post-hoc recalibration under covariate shift}
Table~\ref{tab:shift} and Figure~\ref{fig:fig2} reveal a sharp inversion between ID and shifted regimes. In-distribution, every calibrator lowers ECE significantly relative to Unadjusted (all $q_{\text{BH}} < 10^{-15}$, Table~\ref{tab:wilcox}), and Temperature/Platt lower NLL (0.3195 to 0.3145 / 0.3140). Under shift, however, Friedman tests across the 4 calibrators find \textbf{no significant ECE improvement} on Noise $\sigma=1.0$ ($p=0.615$), Missingness 30\% ($p=0.552$), or natural Tail OOD ($p=0.301$, Table~\ref{tab:friedman}), while \textbf{NLL diverges severely} ($p < 10^{-4}$). Isotonic Regression saturates at probability clip boundaries on <<ISO_ID_SAT>>\% of ID predictions and <<ISO_TAIL_SAT>>\% of Tail OOD predictions, raising Tail OOD NLL from <<TAIL_NLL_U>> to <<TAIL_NLL_ISO>> ($q_{\text{BH}} < 10^{-33}$) and Noise $\sigma=1.5$ NLL to 1.1794.

\begin{table}[t]
\centering
\caption{Pooled calibration, proper scoring loss, boundary saturation, and conformal coverage across shift regimes.}
\label{tab:shift}
\scriptsize
\begin{tabular}{llrrrrrrr}
\toprule
Regime & Calibrator & AUROC & ECE$_{15}$ & AECE$_{15}$ & NLL & Brier & Sat. \% & Cov$_{90}$ \\
\midrule
<<T2_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig2_calibrator_shift_curves.pdf}
  \caption{(A) Mean ECE-15 and (B) NLL across ID, Gaussian noise, and missingness shifts for all 4 calibrators.}
  \label{fig:fig2}
\end{figure}

\subsection{Natural feature-tail covariate shift and model ranking inversion}
On the 11 continuous benchmarks supporting natural feature-tail splits (central 80\% to outer 20\% tails), \texttt{TabResNet} reverses its ID ranking: despite placing fifth in-distribution (AUROC 0.8868), it achieves the \textbf{strongest natural tail extrapolation} across all 6 families (AUROC <<TRN_TAIL_AUC>>, ECE <<TRN_TAIL_ECE>>, NLL <<TRN_TAIL_NLL>>, Table~\ref{tab:tail}, Figure~\ref{fig:fig3}). By dataset, \texttt{adult} (\texttt{capital-gain} tails) suffers the steepest calibration jump (+0.2136 ECE, from 0.0274 to 0.2411), followed by \texttt{phoneme} (+0.0899) and \texttt{banknote-auth} (+0.0876).

\begin{table}[t]
\centering
\caption{Natural feature-tail OOD matrix (6 models $\times$ 4 calibrators across 11 continuous benchmarks, 55 folds per cell).}
\label{tab:tail}
\scriptsize
\begin{tabular}{llrrrrrrr}
\toprule
Model & Calibrator & AUROC & ECE$_{15}$ & NLL & Brier & Bias & Cov$_{90}$ & Sat. \% \\
\midrule
<<T3_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig3_natural_tail_shift.pdf}
  \caption{(A) Per-dataset ID vs. Tail OOD ECE-15 dumbbells. (B) Tail OOD NLL heatmap across models and calibrators.}
  \label{fig:fig3}
\end{figure}

\subsection{RQ3: Selective prediction and split conformal coverage collapse}
Table~\ref{tab:sel} and Figure~\ref{fig:fig4} evaluate downstream risk control under Temperature Scaling. In-distribution, split conformal prediction honors its 90\% target across every model (<<ID_COV>>\% mean coverage, ~82\% singletons). Under shift, exchangeability breaks down and coverage drops systematically to <<TAIL_COV>>\% (Tail OOD), <<MISS_COV>>\% (Missingness 30\%), and <<NOISE_COV>>\% (Noise $\sigma=1.0$; HistGBDT drops to 76.0\% and XGBoost to 76.1\%). On reliability diagnostics (Figure~\ref{fig:fig5}), randomized ensembles (\texttt{RF}, \texttt{ET}) remain underconfident ($\text{Bias} < 0$) across ID and Tail OOD, whereas boosted trees, \texttt{L2-LR}, and \texttt{TabResNet} swing sharply overconfident under noise ($\text{Bias} > +0.10$).

\begin{table}[t]
\centering
\caption{Selective prediction and 90\% split conformal performance under Temperature Scaling across 4 regimes.}
\label{tab:sel}
\scriptsize
\begin{tabular}{llrrrrrrr}
\toprule
Regime & Model & AUROC & AURC & Risk@80 & Err. Red. & Cov$_{90}$ & Set Size & Sing. \% \\
\midrule
<<T4_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig4_selective_and_conformal.pdf}
  \caption{(A) Pooled risk-coverage curves under Temperature Scaling. (B) Empirical 90\% split conformal coverage under shift.}
  \label{fig:fig4}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig5_reliability_and_bias.pdf}
  \caption{(A) Pooled reliability diagrams comparing ID vs. Tail OOD. (B) Signed confidence bias (Conf $-$ Acc) across models.}
  \label{fig:fig5}
\end{figure}

\subsection{RQ4: Dataset stratification, hypothesis tests, and collapse predictors}
Table~\ref{tab:ds} reports dataset-level heterogeneity across all 12 benchmarks (noting \texttt{PhishingWebsites} contains only ordinal indicators, so numeric Gaussian noise leaves its ECE unchanged at 0.0140). HC3 robust regressions (Figure~\ref{fig:fig6}, Appendix Table~\ref{tab:ols}) explain 33.6\% of variance in $\Delta\text{ECE}$ and 27.5\% in $\Delta\text{NLL}$: higher shift severity and minority-class balance worsen degradation, Extra Trees significantly dampens both $\Delta\text{ECE}$ and $\Delta\text{NLL}$ relative to \texttt{L2-LR}, and all three post-hoc calibrators increase $\Delta\text{NLL}$ under shift relative to Unadjusted probabilities.

\begin{table}[t]
\centering
\caption{Per-dataset summary across 12 OpenML binary classification benchmarks (5 seeds each).}
\label{tab:ds}
\scriptsize
\begin{tabular}{lrrrrrrrrr}
\toprule
Dataset & Raw (Used) & $d$ & Min. \% & ID AUC & ID ECE & N1 ECE$_T$ & Tail AUC & Tail ECE ($\Delta$) & Tail Cov \\
\midrule
<<T5_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\textwidth]{../results/figures/fig6_collapse_predictors.pdf}
  \caption{Standardized HC3 OLS coefficients (95\% CIs) predicting shift-induced $\Delta\text{ECE}$ and $\Delta\text{NLL}$.}
  \label{fig:fig6}
\end{figure}

\begin{table}[t]
\centering
\caption{Friedman omnibus tests across 6 models and 4 calibrators (dataset-level blocks).}
\label{tab:friedman}
\scriptsize
\begin{tabular}{lllrrr}
\toprule
Test & Regime & Metric & Blocks & $\chi^2_F$ & $p$-value \\
\midrule
<<T6_FRIEDMAN_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Paired Wilcoxon signed-rank comparisons vs. Unadjusted with Cliff's $\delta$ and BH-FDR $q$-values.}
\label{tab:wilcox}
\scriptsize
\begin{tabular}{lllrrrrr}
\toprule
Regime & Metric & Comparison & Base & Alt. & Diff. & Cliff's $\delta$ & $q_{\text{BH}}$ \\
\midrule
<<T7_WILCOX_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\section{Discussion, recommendations, and threats to validity}
First, teams deploying tabular probabilities should avoid Isotonic Regression when test inputs may drift or fall in feature tails; bounded clipping causes severe NLL penalties ($+0.156$ to $+0.347$). Second, split conformal thresholds calibrated on ID data cannot guarantee 90\% coverage under shift without density-ratio weighting \citep{tibshirani2019conformal}. Third, smooth neural residuals (\texttt{TabResNet}) merit reconsideration whenever covariate extrapolation into extreme feature tails matters more than ID AUROC. Limitations include binary-only tasks, a 10,000-row stratified cap on 5 large datasets, single-feature MI-selected tail splits, and CPU-constrained hyperparameter grids without per-dataset tuning.

\section{Open problems and future work}
Three directions follow directly from these findings: (1) shift-aware recalibration that shrinks logits toward base rates when OOD Mahalanobis distance rises; (2) importance-weighted conformal wrappers for tabular missingness and feature-tail drift; and (3) multi-class and temporal enterprise datasets measuring calibration decay over rolling time windows.

\section{Conclusion}
Across 12,840 evaluations spanning 12 real-world OpenML benchmarks, post-hoc calibration improves reliability in-distribution yet fails to protect ECE or NLL under covariate shift, while Isotonic Regression aggressively degrades proper scoring loss through boundary saturation. Trustworthy tabular machine learning requires evaluating tail shift, signed confidence bias, selective risk-coverage, and conformal coverage alongside AUROC.

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{HC3 robust regression estimates and reproducibility}
Table~\ref{tab:ols} reports full HC3 OLS estimates from Equation (5). All experiments, tables, figures, and manuscript files reproduce deterministically via \texttt{src/01\_run\_experiments.py} through \texttt{src/06\_build\_site.py} at \texttt{<<REPO_URL_ESC>>}.

\begin{table}[h]
\centering
\caption{Full HC3 robust OLS regression predicting shift-induced $\Delta\text{ECE}$ and $\Delta\text{NLL}$ relative to each fold's ID baseline.}
\label{tab:ols}
\scriptsize
\begin{tabular}{llrrrrr}
\toprule
Outcome & Predictor & $\beta$ & SE$_{\text{HC3}}$ & 95\% CI & $t$ & $q_{\text{BH}}$ \\
\midrule
<<A1_OLS_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\end{document}
"""

    repl_tex = {
        "<<TITLE>>": title_str,
        "<<AUTHOR>>": latex_escape(AUTHOR_META["name"]),
        "<<AFFIL>>": latex_escape(AUTHOR_META["affiliation"]),
        "<<EMAIL>>": latex_escape(AUTHOR_META["email"]),
        "<<SCHOLAR_URL>>": AUTHOR_META["scholar_url"],
        "<<REPO_URL>>": AUTHOR_META["repo_url"],
        "<<REPO_URL_ESC>>": latex_escape(AUTHOR_META["repo_url"]),
        "<<DATE>>": latex_escape(AUTHOR_META["date"]),
        "<<N_SAMPLES>>": f"{cohort['total_samples_used']:,}",
        "<<N_EVAL>>": f"{cohort['n_total_eval_rows']:,}",
        "<<RHO_ID>>": f"{h['spearman_id_unadj_auroc_ece']:.4f}",
        "<<RHO_ID_T>>": f"{h['spearman_id_temp_auroc_ece']:.4f}",
        "<<P_ID_TEX>>": fmt_p_tex(h["spearman_id_unadj_p"]).strip("$"),
        "<<RF_AUC>>": f"{t1_map['RF']['auroc_mean']:.4f}",
        "<<HGB_AUC>>": f"{t1_map['HistGBDT']['auroc_mean']:.4f}",
        "<<HGB_ECE>>": f"{t1_map['HistGBDT']['ece_unadj']:.4f}",
        "<<ISO_ID_SAT>>": f"{h['id_iso_boundary_sat_pct']:.2f}",
        "<<ISO_TAIL_SAT>>": f"{h['tail_iso_boundary_sat_pct']:.2f}",
        "<<TAIL_NLL_U>>": f"{h['tail_nll_unadj']:.4f}",
        "<<TAIL_NLL_ISO>>": f"{h['tail_nll_iso']:.4f}",
        "<<ID_COV>>": f"{h['id_conf_cov_90_temp']:.2f}",
        "<<TAIL_COV>>": f"{h['tail_conf_cov_90_temp']:.2f}",
        "<<MISS_COV>>": f"{h['miss30_conf_cov_90_temp']:.2f}",
        "<<NOISE_COV>>": f"{h['noise1_conf_cov_90_temp']:.2f}",
        "<<TRN_TAIL_AUC>>": f"{t3_map[('TabResNet','Unadjusted')]['auroc_mean']:.4f}",
        "<<TRN_TAIL_ECE>>": f"{t3_map[('TabResNet','Unadjusted')]['ece_15_mean']:.4f}",
        "<<TRN_TAIL_NLL>>": f"{t3_map[('TabResNet','Unadjusted')]['nll_mean']:.4f}",
        "<<T1_ROWS>>": t1_tex(),
        "<<T2_ROWS>>": t2_tex(),
        "<<T3_ROWS>>": t3_tex(),
        "<<T4_ROWS>>": t4_tex(),
        "<<T5_ROWS>>": t5_tex(),
        "<<T6_FRIEDMAN_ROWS>>": t6_tex(),
        "<<T7_WILCOX_ROWS>>": t7b_tex(),
        "<<A1_OLS_ROWS>>": a1_tex(),
    }
    latex_doc = latex_template
    for k, v in repl_tex.items():
        latex_doc = latex_doc.replace(k, v)
    (PAPER_DIR / "paper.tex").write_text(latex_doc, encoding="utf-8")

    # HTML row builders
    def html_rows_t1() -> str:
        out = []
        for _, r in t1_df.iterrows():
            star = "<sup>&dagger;</sup>" if r["is_pareto_auroc_ece"] else ""
            cls = ' class="pareto-row"' if r["is_pareto_auroc_ece"] else ""
            out.append(
                f"<tr{cls}><td>{html.escape(r['model'])}{star}</td>"
                f"<td class='num'>{r['auroc_mean']:.4f} [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}]</td>"
                f"<td class='num'>{r['auprc_mean']:.4f}</td><td class='num'>{r['accuracy_mean']:.4f}</td>"
                f"<td class='num'>{r['ece_unadj']:.4f}</td><td class='num'>{r['ece_temp']:.4f}</td>"
                f"<td class='num'>{r['nll_unadj']:.4f}</td><td class='num'>{r['nll_temp']:.4f}</td>"
                f"<td class='num'>{r['conf_cov_90']*100:.1f}%</td><td class='num'>{r['train_time_sec']:.2f}s</td></tr>"
            )
        return "\n".join(out)

    def html_rows_t2() -> str:
        out = []
        keep = ["ID", "Noise_0.50", "Noise_1.00", "Noise_1.50", "Miss_0.15", "Miss_0.30", "Miss_0.45", "Tail_OOD"]
        sub = t2_df[t2_df["regime"].isin(keep)]
        prev = None
        for _, r in sub.iterrows():
            cls = ' class="cal-divider"' if (prev is not None and r["regime"] != prev) else ""
            prev = r["regime"]
            out.append(
                f"<tr{cls}><td>{html.escape(r['regime'])}</td><td>{r['calibrator']}</td>"
                f"<td class='num'>{r['auroc_mean']:.4f}</td><td class='num'>{r['ece_15_mean']:.4f}</td>"
                f"<td class='num'>{r['aece_15_mean']:.4f}</td><td class='num'>{r['nll_mean']:.4f}</td>"
                f"<td class='num'>{r['brier_mean']:.4f}</td><td class='num'>{r['boundary_sat_pct']:.1f}%</td>"
                f"<td class='num'>{r['conformal_cov_90']*100:.1f}%</td></tr>"
            )
        return "\n".join(out)

    def html_rows_t3() -> str:
        out = []
        prev = None
        for _, r in t3_df.iterrows():
            cls = ' class="cal-divider"' if (prev is not None and r["model"] != prev) else ""
            prev = r["model"]
            out.append(
                f"<tr{cls}><td>{html.escape(r['model'])}</td><td>{r['calibrator']}</td>"
                f"<td class='num'>{r['auroc_mean']:.4f}</td><td class='num'>{r['ece_15_mean']:.4f}</td>"
                f"<td class='num'>{r['nll_mean']:.4f}</td><td class='num'>{r['brier_mean']:.4f}</td>"
                f"<td class='num'>{r['signed_conf_bias']:+.4f}</td><td class='num'>{r['conformal_cov_90']*100:.1f}%</td>"
                f"<td class='num'>{r['boundary_sat_pct']:.1f}%</td></tr>"
            )
        return "\n".join(out)

    def html_rows_t4() -> str:
        out = []
        prev = None
        for _, r in t4_df.iterrows():
            cls = ' class="cal-divider"' if (prev is not None and r["regime"] != prev) else ""
            prev = r["regime"]
            out.append(
                f"<tr{cls}><td>{html.escape(r['regime'])}</td><td>{html.escape(r['model'])}</td>"
                f"<td class='num'>{r['auroc_mean']:.4f}</td><td class='num'>{r['aurc_mean']:.4f}</td>"
                f"<td class='num'>{r['risk_at_80_cov']:.4f}</td><td class='num'>{r['err_red_at_80_pct']:.1f}%</td>"
                f"<td class='num'>{r['conformal_cov_90']*100:.1f}%</td><td class='num'>{r['conformal_set_size']:.3f}</td>"
                f"<td class='num'>{r['conformal_singleton_pct']:.1f}%</td></tr>"
            )
        return "\n".join(out)

    def html_rows_t5() -> str:
        out = []
        for _, r in t5_df.iterrows():
            tau = "N/A" if pd.isna(r["tail_auroc"]) else f"{r['tail_auroc']:.4f}"
            tece = "N/A" if pd.isna(r["tail_ece_unadj"]) else f"{r['tail_ece_unadj']:.4f} ({r['tail_delta_ece_unadj']:+.4f})"
            tcov = "N/A" if pd.isna(r["tail_conf_cov_90"]) else f"{r['tail_conf_cov_90']*100:.1f}%"
            out.append(
                f"<tr><td><code>{html.escape(r['dataset'])}</code></td>"
                f"<td class='num'>{int(r['n_raw']):,} ({int(r['n_used']):,})</td>"
                f"<td class='num'>{int(r['d_features'])}</td><td class='num'>{r['minority_rate_pct']:.1f}%</td>"
                f"<td class='num'>{r['id_auroc']:.4f}</td><td class='num'>{r['id_ece_unadj']:.4f}</td>"
                f"<td class='num'>{r['noise1_ece_temp']:.4f}</td><td class='num'>{tau}</td>"
                f"<td class='num'>{tece}</td><td class='num'>{tcov}</td></tr>"
            )
        return "\n".join(out)

    def html_rows_t6() -> str:
        return "\n".join(
            f"<tr><td>{html.escape(r['test_type'])}</td><td>{html.escape(r['regime'])}</td>"
            f"<td><code>{html.escape(r['metric'])}</code></td><td class='num'>{int(r['n_blocks'])}</td>"
            f"<td class='num'>{r['statistic']:.2f}</td><td class='num'>{fmt_p(float(r['p_raw']))}</td></tr>"
            for _, r in t7a_df.iterrows()
        )

    def html_rows_t7b() -> str:
        out = []
        prev = None
        for _, r in t7b_df.iterrows():
            cls = ' class="cal-divider"' if (prev is not None and r["regime"] != prev) else ""
            prev = r["regime"]
            out.append(
                f"<tr{cls}><td>{html.escape(r['regime'])}</td><td><code>{html.escape(r['metric'])}</code></td>"
                f"<td>{html.escape(r['comparison'])}</td><td class='num'>{r['mean_base']:.4f}</td>"
                f"<td class='num'>{r['mean_alt']:.4f}</td><td class='num'>{r['mean_diff']:+.4f}</td>"
                f"<td class='num'>{r['cliffs_delta']:+.3f}</td><td class='num'>{fmt_p(float(r['q_bh']))}</td></tr>"
            )
        return "\n".join(out)

    def html_rows_a1() -> str:
        out = []
        prev = None
        for _, r in t6_df.iterrows():
            cls = ' class="cal-divider"' if (prev is not None and r["outcome"] != prev) else ""
            prev = r["outcome"]
            fl = html.escape(PRED_LABELS.get(str(r["feature"]), str(r["feature"])))
            out.append(
                f"<tr{cls}><td>{html.escape(r['outcome'])}</td><td>{fl}</td>"
                f"<td class='num'>{r['beta']:+.4f}</td><td class='num'>{r['se_hc3']:.4f}</td>"
                f"<td class='num'>[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]</td>"
                f"<td class='num'>{r['t_stat']:+.2f}</td><td class='num'>{fmt_p(float(r['q_bh']))}</td></tr>"
            )
        return "\n".join(out)

    refs_html = "\n".join(f'<p id="ref-{rid}" class="ref-item">{rtxt}</p>' for rid, rtxt in REFERENCES_LIST)
    fig_uris = {f"fig{i}": img_to_data_uri(FIG_DIR / name) for i, name in [
        (1, "fig1_auroc_vs_calibration.png"),
        (2, "fig2_calibrator_shift_curves.png"),
        (3, "fig3_natural_tail_shift.png"),
        (4, "fig4_selective_and_conformal.png"),
        (5, "fig5_reliability_and_bias.png"),
        (6, "fig6_collapse_predictors.png"),
    ]}

    html_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title><<TITLE>></title>
<style>
<<FONT_FACES>>
@page {
  size: letter portrait;
  margin: 0.90in 0.96in 0.90in 0.96in;
  @bottom-center {
    content: counter(page);
    font-family: 'CMU Serif', Georgia, serif;
    font-size: 9pt;
    color: #222222;
  }
}
body {
  font-family: 'CMU Serif', Georgia, serif;
  font-size: 10.1pt;
  line-height: 1.43;
  color: #111111;
  margin: 0;
  padding: 0;
}
.paper-header {
  border-top: 2.2pt solid #14558F;
  border-bottom: 0.75pt solid #333333;
  padding: 10pt 0 9pt 0;
  margin-bottom: 14pt;
}
.paper-title {
  font-size: 16.4pt;
  font-weight: bold;
  line-height: 1.24;
  color: #0D1B2A;
  margin: 0 0 9pt 0;
}
.author-grid { display: table; width: 100%; }
.author-col-left { display: table-cell; width: 55%; vertical-align: top; padding-right: 12pt; }
.author-col-right { display: table-cell; width: 45%; vertical-align: top; font-size: 9pt; line-height: 1.42; }
.author-name { font-weight: bold; font-size: 10.5pt; }
.author-affil { font-size: 9pt; color: #333333; }
.author-email { font-family: 'CMU Typewriter Text', monospace; font-size: 8.6pt; color: #14558F; }
a { color: #14558F; text-decoration: none; }
.abstract-section { width: 90%; margin: 0 auto 14pt auto; }
.abstract-heading { font-family: 'CMU Sans Serif', sans-serif; font-size: 10.8pt; font-weight: bold; text-align: center; margin-bottom: 6pt; }
.abstract-body { font-size: 9.2pt; line-height: 1.39; text-align: justify; hyphens: auto; margin: 0 0 6pt 0; }
.keywords-line { font-size: 8.8pt; color: #222222; margin: 0; }
h1 { font-family: 'CMU Sans Serif', sans-serif; font-size: 12.1pt; font-weight: bold; color: #0D1B2A; margin: 14pt 0 5pt 0; break-after: avoid; }
h1 .sec-num { color: #14558F; margin-right: 6pt; }
h2 { font-family: 'CMU Sans Serif', sans-serif; font-size: 10.3pt; font-weight: bold; color: #14558F; margin: 10pt 0 4pt 0; break-after: avoid; }
p { margin: 0 0 6.5pt 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 3pt 0 8pt 17pt; padding: 0; }
li { margin-bottom: 3pt; text-align: justify; }
code { font-family: 'CMU Typewriter Text', monospace; font-size: 8.6pt; color: #1B365D; }
.eq-row { display: table; width: 100%; margin: 6pt 0 7pt 0; break-inside: avoid; }
.eq-math { display: table-cell; text-align: center; vertical-align: middle; font-size: 9.2pt; padding: 2pt 6pt; }
.eq-num { display: table-cell; width: 30pt; text-align: right; vertical-align: middle; font-size: 9.2pt; color: #333333; }
.takeaway-box { border: 1pt solid #14558F; background: #F6F9FC; border-radius: 3pt; padding: 7pt 10pt; margin: 8pt 0 10pt 0; font-size: 9.1pt; break-inside: avoid; }
.takeaway-box b { font-family: 'CMU Sans Serif', sans-serif; color: #0D1B2A; }
.table-block { margin: 9pt 0 11pt 0; break-inside: avoid; }
.table-caption { font-size: 8.8pt; line-height: 1.3; margin-bottom: 4pt; text-align: left; }
.table-caption b { font-family: 'CMU Sans Serif', sans-serif; color: #0D1B2A; }
table { width: 100%; border-collapse: collapse; font-size: 7.7pt; line-height: 1.24; border-top: 1.3pt solid #14558F; border-bottom: 1.3pt solid #14558F; }
thead th { text-align: left; font-family: 'CMU Sans Serif', sans-serif; font-weight: bold; font-size: 7.5pt; color: #0D1B2A; padding: 3.5pt 3.5pt; border-bottom: 0.75pt solid #333333; }
thead th.num, tbody td.num { text-align: right; font-variant-numeric: tabular-nums; }
tbody td { padding: 2.3pt 3.5pt; vertical-align: top; }
tr.pareto-row { background: #EFF7F4; }
tr.cal-divider { border-top: 0.6pt solid #CBD5E0; }
.figure-block { margin: 10pt 0 11pt 0; text-align: center; break-inside: avoid; }
.figure-block img { width: 98%; height: auto; display: block; margin: 0 auto 4pt auto; }
.figure-caption { font-size: 8.8pt; line-height: 1.32; text-align: justify; width: 98%; margin: 0 auto; }
.figure-caption b { font-family: 'CMU Sans Serif', sans-serif; color: #0D1B2A; }
.ref-item { font-size: 8.4pt; line-height: 1.31; margin: 0 0 4pt 16pt; text-indent: -16pt; text-align: left; }
</style>
</head>
<body>

<div class="paper-header">
  <div class="paper-title"><<TITLE>></div>
  <div class="author-grid">
    <div class="author-col-left">
      <div class="author-name"><<AUTHOR>></div>
      <div class="author-affil"><<AFFIL>></div>
      <div class="author-email"><<EMAIL>></div>
    </div>
    <div class="author-col-right">
      <div><b>GitHub:</b> <a href="<<REPO_URL>>"><<REPO_URL>></a></div>
      <div><b>Google Scholar:</b> <a href="<<SCHOLAR_URL>>">Google Scholar Profile</a></div>
      <div><b>Date:</b> <<DATE>></div>
    </div>
  </div>
</div>

<div class="abstract-section">
  <div class="abstract-heading">Abstract</div>
  <p class="abstract-body">
    Tabular machine learning systems rely on predicted probabilities for risk thresholding, selective abstention, and conformal prediction sets, yet benchmark evaluations report rank discrimination (AUROC) almost exclusively. We conduct a leak-free empirical audit spanning <b>12 OpenML binary benchmarks</b> (<<N_SAMPLES>> rows used), <b>6 model families</b> (L2-LR, Random Forest, Extra Trees, HistGBDT, XGBoost, and a PyTorch TabResNet), <b>5 stratified seeds</b>, and <b>4 post-hoc calibrators</b> (Unadjusted, Temperature Scaling, Platt Scaling, Isotonic Regression), yielding <b><<N_EVAL>> evaluation runs</b> across in-distribution (ID), Gaussian noise, missingness imputation, and natural feature-tail covariate shift (11 continuous benchmarks). In-distribution, higher AUROC strongly tracks lower calibration error (Spearman &rho; = <<RHO_ID>>, <i>p</i> <<P_ID_HTML>>), with Random Forest (<<RF_AUC>>) and HistGBDT (<<HGB_AUC>>, ECE <<HGB_ECE>>) anchoring the Pareto frontier. Under covariate shift, however, the calibration edge of post-hoc recalibration vanishes: Friedman tests show no significant ECE differences among the 4 calibrators on Noise &sigma;=1.0 (<i>p</i> = 0.615), Missingness 30% (<i>p</i> = 0.552), or natural Tail OOD (<i>p</i> = 0.301), while proper scoring loss (NLL) diverges strongly (<i>p</i> &lt; 10<sup>-4</sup>). Isotonic Regression triggers boundary saturation on <b><<ISO_ID_SAT>>%</b> of ID predictions and <b><<ISO_TAIL_SAT>>%</b> of Tail OOD predictions, raising Tail OOD NLL from <<TAIL_NLL_U>> (Unadjusted) to <b><<TAIL_NLL_ISO>></b> (<i>q</i><sub>BH</sub> &lt; 10<sup>-33</sup>). Split conformal 90% coverage drops from <b><<ID_COV>>%</b> (ID) to <<TAIL_COV>>% (Tail OOD), <<MISS_COV>>% (Missingness 30%), and <b><<NOISE_COV>>%</b> (Noise &sigma;=1.0). On natural feature tails, TabResNet reverses its ID ranking to achieve the strongest tail extrapolation (AUROC <<TRN_TAIL_AUC>>, ECE <<TRN_TAIL_ECE>>, NLL <<TRN_TAIL_NLL>>).
  </p>
  <p class="keywords-line"><b>Keywords:</b> Probability Calibration, Covariate Shift, Tabular Machine Learning, Selective Prediction, Conformal Prediction, Post-Hoc Recalibration</p>
</div>

<h1><span class="sec-num">1</span>Introduction</h1>
<p>Operational tabular models in finance, medicine, cybersecurity, and industrial forecasting rarely act on binary decisions alone; they emit predicted probabilities consumed by decision thresholds, abstention policies, and uncertainty sets (<<CITE_GUO>>; <<CITE_OVADIA>>). While gradient-boosted trees frequently dominate standard tabular benchmarks (<<CITE_GRINSZTAJN>>; <<CITE_CHEN>>), ranking metrics such as AUROC remain blind to whether predicted probabilities match true empirical error rates after deployment.</p>
<p>This gap matters acutely under covariate shift, when incoming records carry sensor noise, missing attributes, or extreme feature values outside the training core. We evaluate four research questions across 12 OpenML binary classification benchmarks and <<N_EVAL>> leak-free evaluations:</p>
<ul>
  <li><b>RQ1 (Discrimination vs. Calibration):</b> How closely do AUROC, ECE-15, NLL, and training time align in-distribution across linear, bagged, boosted, and neural tabular architectures?</li>
  <li><b>RQ2 (Post-Hoc Recalibration Under Shift):</b> Do Temperature Scaling, Platt Scaling, and Isotonic Regression improve reliability under noise, missingness, and natural feature-tail shift?</li>
  <li><b>RQ3 (Selective Prediction and Conformal Coverage):</b> How severely do selective risk-coverage curves and 90% split conformal coverage erode under shift?</li>
  <li><b>RQ4 (Drivers of Calibration Collapse):</b> Which shift regimes, dataset statistics, model families, and calibrators drive &Delta;ECE and &Delta;NLL under distribution shift?</li>
</ul>

<div class="takeaway-box">
  <b>Summary.</b> Post-hoc recalibration significantly reduces ECE in-distribution (all <i>q</i><sub>BH</sub> &lt; 10<sup>-15</sup>), yet provides no significant ECE separation under Gaussian noise (<i>p</i> = 0.615), missingness (<i>p</i> = 0.552), or natural tail shift (<i>p</i> = 0.301). Isotonic Regression saturates near 0/1 boundaries on 27.04% of tail predictions and severely degrades NLL, while 90% split conformal coverage falls to 78.48% under noise shift.
</div>

<h1><span class="sec-num">2</span>Background and related work</h1>
<p>Proper scoring rules such as the Brier score and its reliability-resolution decomposition (<<CITE_BRIER>>; <<CITE_MURPHY>>) provide foundational metrics for probabilistic forecasts. Post-hoc methods such as Platt Scaling (<<CITE_PLATT>>) and Isotonic Regression (<<CITE_ZADROZNY>>; <<CITE_NICULESCU>>) adjust scores after training, while Temperature Scaling (<<CITE_GUO>>) applies a single logit scalar. Modern audits emphasize adaptive binning and calibration under shift (<<CITE_NAEINI>>; <<CITE_NIXON>>; <<CITE_OVADIA>>). On tabular benchmarks, XGBoost (<<CITE_CHEN>>), Random Forests (<<CITE_BREIMAN>>), Extra Trees (<<CITE_GEURTS>>), and residual neural models (<<CITE_GORISHNIY>>) exhibit distinct bias-variance profiles (<<CITE_GRINSZTAJN>>). Downstream safety mechanisms rely on selective classification (<<CITE_GEIFMAN>>) and split conformal prediction (<<CITE_VOVK>>; <<CITE_ANGELOPOULOS>>), whose exchangeability guarantee degrades under covariate shift (<<CITE_TIBSHIRANI>>).</p>

<h1><span class="sec-num">3</span>Experimental design and mathematical definitions</h1>
<p>We evaluate 12 binary OpenML benchmarks spanning 4 to 57 features and 748 to 48,842 raw rows (stratified cap <i>n</i><sub>max</sub> = 10,000 on 5 large datasets, totaling <<N_SAMPLES>> processed rows per evaluation sweep). Across 5 stratified seeds (42-46), each dataset splits strictly into 55% Train, 10% Validation (early stopping), 15% Calibration (calibrators and split conformal quantiles), and 20% Test. All imputers, scalers, and one-hot encoders fit exclusively on Train.</p>

<p>Six model families are compared: <code>L2-LR</code>, <code>RF</code> (200 trees), <code>ET</code> (200 trees), <code>HistGBDT</code> (200 iterations), <code>XGBoost</code> (200 trees, depth 6), and PyTorch <code>TabResNet</code> (hidden width 128, 2 residual LayerNorm+SiLU+Dropout blocks, AdamW, cosine decay). On Calibration logits <i>z</i> = logit(clip(<i>p</i>, &epsilon;, 1&minus;&epsilon;)) with &epsilon; = 10<sup>-6</sup>, we fit Temperature Scaling, Platt Scaling, and clipped Isotonic Regression:</p>
<div class="eq-row">
  <div class="eq-math"><i>p&#770;</i><sub>Temp</sub>(<i>x</i>) = &sigma;(<i>z</i>(<i>x</i>) / <i>T</i>), &nbsp;&nbsp;&nbsp; <i>p&#770;</i><sub>Platt</sub>(<i>x</i>) = &sigma;(<i>a</i>&middot;<i>z</i>(<i>x</i>) + <i>b</i>).</div>
  <div class="eq-num">(1)</div>
</div>
<p>We evaluate four regimes: In-Distribution (<code>ID</code>), Gaussian noise (&sigma; &isin; {0.25, 0.50, 1.00, 1.50} on standardized numeric features), MCAR missingness (<i>m</i> &isin; {0.15, 0.30, 0.45} imputed by training medians/modes), and natural feature-tail shift (<code>Tail_OOD</code>: central 80% [<i>q</i><sub>10</sub>, <i>q</i><sub>90</sub>] of the highest-mutual-information continuous feature holds Train/Val/Cal; extreme 20% tails form Test; 11 datasets qualify because <code>PhishingWebsites</code> has only ordinal indicators).</p>

<div class="eq-row">
  <div class="eq-math">ECE<sub>15</sub> = &Sigma;<sub><i>b</i>=1..15</sub> (|<i>B</i><sub><i>b</i></sub>|/<i>n</i>) |<i>p&#772;</i><sub><i>b</i></sub> &minus; <i>y&#772;</i><sub><i>b</i></sub>|, &nbsp;&nbsp; NLL = &minus;(1/<i>n</i>) &Sigma; [<i>y</i><sub><i>i</i></sub> log <i>p</i><sub><i>i</i></sub> + (1&minus;<i>y</i><sub><i>i</i></sub>) log(1&minus;<i>p</i><sub><i>i</i></sub>)].</div>
  <div class="eq-num">(2)</div>
</div>
<div class="eq-row">
  <div class="eq-math">BS = &Sigma; (|<i>B</i><sub><i>b</i></sub>|/<i>n</i>)(<i>p&#772;</i><sub><i>b</i></sub> &minus; <i>y&#772;</i><sub><i>b</i></sub>)<sup>2</sup> &minus; &Sigma; (|<i>B</i><sub><i>b</i></sub>|/<i>n</i>)(<i>y&#772;</i><sub><i>b</i></sub> &minus; <i>y&#772;</i>)<sup>2</sup> + <i>y&#772;</i>(1 &minus; <i>y&#772;</i>).</div>
  <div class="eq-num">(3)</div>
</div>
<p>Split conformal prediction (<<CITE_VOVK>>; <<CITE_ANGELOPOULOS>>) calibrates nonconformity scores <i>s</i>(<i>x</i>, <i>y</i>) = 1 &minus; <i>p</i><sub><i>y</i></sub>(<i>x</i>) at &alpha; = 0.10 (90% target coverage):</p>
<div class="eq-row">
  <div class="eq-math"><i>q&#770;</i><sub>90</sub> = Quantile({<i>s</i>(<i>x</i><sub><i>j</i></sub>, <i>y</i><sub><i>j</i></sub>)}; &lceil;(<i>n</i><sub>cal</sub>+1)(1&minus;&alpha;)&rceil; / <i>n</i><sub>cal</sub>), &nbsp;&nbsp; <i>C</i>(<i>x</i>) = {<i>y</i> : <i>s</i>(<i>x</i>, <i>y</i>) &le; <i>q&#770;</i><sub>90</sub>}.</div>
  <div class="eq-num">(4)</div>
</div>
<p>Group tests use Friedman omnibus tests, paired Wilcoxon signed-rank tests, Cliff's &delta; (<<CITE_CLIFF>>), and Benjamini-Hochberg FDR control (<<CITE_BH>>). HC3 robust OLS predicts shift-induced degradation relative to each fold's ID baseline:</p>
<div class="eq-row">
  <div class="eq-math">&Delta;<i>M</i><sub><i>d</i>,<i>s</i>,<i>m</i>,<i>c</i>,<i>r</i></sub> = &beta;<sub>0</sub> + <b>x</b><sub><i>d</i>,<i>s</i>,<i>m</i>,<i>c</i>,<i>r</i></sub><sup>T</sup> <b>&beta;</b> + &epsilon;<sub><i>d</i>,<i>s</i>,<i>m</i>,<i>c</i>,<i>r</i></sub>, &nbsp;&nbsp; <i>M</i> &isin; {ECE<sub>15</sub>, NLL}.</div>
  <div class="eq-num">(5)</div>
</div>

<h1><span class="sec-num">4</span>Empirical results</h1>
<h2>4.1 RQ1: In-distribution discrimination, calibration, and compute efficiency</h2>
<p>Across 12 benchmarks and 60 folds per model (Table 1, Figure 1), stronger AUROC tracks lower unadjusted ECE-15 (Spearman &rho; = <b><<RHO_ID>></b>, <i>p</i> <<P_ID_HTML>>), tightening further under Temperature Scaling (&rho; = <<RHO_ID_T>>). <b>Random Forest</b> achieves peak AUROC (<<RF_AUC>>), while <b>HistGBDT</b> posts the lowest unadjusted ECE (<<HGB_ECE>>), lowest NLL (0.3015), and trains in under one second per fold. <b>Extra Trees</b> exhibits the largest unadjusted ECE (0.0624), which Temperature Scaling reduces by 30.9% to 0.0431.</p>

<div class="table-block">
  <div class="table-caption"><b>Table 1:</b> In-distribution leaderboard across 12 OpenML binary benchmarks (5 seeds each; 60 folds per model). Dagger (&dagger;) marks Pareto optimality on higher AUROC and lower unadjusted ECE.</div>
  <table>
    <thead><tr><th>Model</th><th class="num">AUROC [95% CI]</th><th class="num">AUPRC</th><th class="num">Acc.</th><th class="num">ECE<sub>U</sub></th><th class="num">ECE<sub>T</sub></th><th class="num">NLL<sub>U</sub></th><th class="num">NLL<sub>T</sub></th><th class="num">Cov<sub>90</sub></th><th class="num">Train</th></tr></thead>
    <tbody><<T1_ROWS>></tbody>
  </table>
</div>

<div class="figure-block">
  <img src="<<FIG1_URI>>" alt="Figure 1: AUROC vs Calibration">
  <div class="figure-caption"><b>Figure 1.</b> (A) In-distribution AUROC versus ECE-15; arrows track shifts from Unadjusted to Temperature Scaling. (B) Mean training time per fold (log scale) versus proper scoring loss (NLL).</div>
</div>

<h2>4.2 RQ2: Collapse of post-hoc recalibration under covariate shift</h2>
<p>In-distribution, every post-hoc calibrator significantly reduces ECE-15 relative to Unadjusted scores (all <i>q</i><sub>BH</sub> &lt; 10<sup>-15</sup>, Table 7). Under covariate shift, however, those gains vanish (Table 2, Figure 2): Friedman tests across all 4 calibrators find <b>no significant ECE differences</b> on Noise &sigma;=1.0 (<i>p</i> = 0.615), Missingness 30% (<i>p</i> = 0.552), or natural Tail OOD (<i>p</i> = 0.301), while <b>NLL differences remain highly significant</b> (<i>p</i> &lt; 10<sup>-4</sup>). Isotonic Regression triggers boundary saturation near 0 or 1 on <b><<ISO_ID_SAT>>%</b> of ID predictions and <b><<ISO_TAIL_SAT>>%</b> of Tail OOD predictions, pushing Tail OOD NLL from <<TAIL_NLL_U>> to <b><<TAIL_NLL_ISO>></b> (<i>q</i><sub>BH</sub> &lt; 10<sup>-33</sup>) and Noise &sigma;=1.5 NLL to 1.1794.</p>

<div class="table-block">
  <div class="table-caption"><b>Table 2:</b> Pooled calibration error, NLL, Brier score, isotonic boundary saturation, and split conformal coverage across shift regimes.</div>
  <table>
    <thead><tr><th>Regime</th><th>Calibrator</th><th class="num">AUROC</th><th class="num">ECE<sub>15</sub></th><th class="num">AECE<sub>15</sub></th><th class="num">NLL</th><th class="num">Brier</th><th class="num">Sat. %</th><th class="num">Cov<sub>90</sub></th></tr></thead>
    <tbody><<T2_ROWS>></tbody>
  </table>
</div>

<div class="figure-block">
  <img src="<<FIG2_URI>>" alt="Figure 2: Calibrator Shift Curves">
  <div class="figure-caption"><b>Figure 2.</b> (A) Mean ECE-15 and (B) NLL across ID, Gaussian noise, and MCAR missingness shifts for all 4 calibrators.</div>
</div>

<h2>4.3 Natural feature-tail covariate shift and model ranking inversion</h2>
<p>On the 11 continuous benchmarks supporting natural feature-tail splits (central 80% train/cal to outer 20% extreme tails test), <b>TabResNet</b> reverses its fifth-place ID ranking to deliver the <b>strongest tail extrapolation</b> across all 6 families (AUROC <b><<TRN_TAIL_AUC>></b>, ECE <<TRN_TAIL_ECE>>, NLL <b><<TRN_TAIL_NLL>></b>, Table 3, Figure 3). Per dataset, <code>adult</code> (<code>capital-gain</code> tails) shows the sharpest ECE spike (+0.2136, from 0.0274 to 0.2411), followed by <code>phoneme</code> (+0.0899) and <code>banknote-auth</code> (+0.0876).</p>

<div class="table-block">
  <div class="table-caption"><b>Table 3:</b> Natural feature-tail OOD matrix (6 models &times; 4 calibrators across 11 continuous benchmarks, 55 folds per cell).</div>
  <table>
    <thead><tr><th>Model</th><th>Calibrator</th><th class="num">AUROC</th><th class="num">ECE<sub>15</sub></th><th class="num">NLL</th><th class="num">Brier</th><th class="num">Bias</th><th class="num">Cov<sub>90</sub></th><th class="num">Sat. %</th></tr></thead>
    <tbody><<T3_ROWS>></tbody>
  </table>
</div>

<div class="figure-block">
  <img src="<<FIG3_URI>>" alt="Figure 3: Natural Feature-Tail Shift">
  <div class="figure-caption"><b>Figure 3.</b> (A) Per-dataset ID versus Tail OOD unadjusted ECE-15 dumbbells. (B) Tail OOD NLL heatmap across models and calibrators.</div>
</div>

<h2>4.4 RQ3: Selective prediction and split conformal coverage collapse</h2>
<p>In-distribution, 90% split conformal prediction holds its nominal guarantee across every model (<<ID_COV>>% mean coverage, ~82% singletons, Table 4, Figure 4). Under shift, empirical coverage drops systematically to <b><<TAIL_COV>>%</b> (Tail OOD), <b><<MISS_COV>>%</b> (Missingness 30%), and <b><<NOISE_COV>>%</b> (Noise &sigma;=1.0, where HistGBDT drops to 76.0% and XGBoost to 76.1%). Reliability diagnostics (Figure 5) explain why: randomized ensembles (<code>RF</code>, <code>ET</code>) remain underconfident (&minus;0.019 and &minus;0.011 on Tail OOD), whereas boosted trees, <code>L2-LR</code>, and <code>TabResNet</code> swing sharply overconfident under noise (&gt; +0.10).</p>

<div class="table-block">
  <div class="table-caption"><b>Table 4:</b> Selective prediction (AURC, Risk@80%, error reduction) and 90% split conformal coverage under Temperature Scaling.</div>
  <table>
    <thead><tr><th>Regime</th><th>Model</th><th class="num">AUROC</th><th class="num">AURC</th><th class="num">Risk@80</th><th class="num">Err. Red.</th><th class="num">Cov<sub>90</sub></th><th class="num">Set Size</th><th class="num">Sing. %</th></tr></thead>
    <tbody><<T4_ROWS>></tbody>
  </table>
</div>

<div class="figure-block">
  <img src="<<FIG4_URI>>" alt="Figure 4: Selective and Conformal">
  <div class="figure-caption"><b>Figure 4.</b> (A) Pooled risk-coverage curves under Temperature Scaling. (B) Empirical 90% split conformal coverage under distribution shift.</div>
</div>

<div class="figure-block">
  <img src="<<FIG5_URI>>" alt="Figure 5: Reliability and Bias">
  <div class="figure-caption"><b>Figure 5.</b> (A) Pooled reliability diagrams comparing ID versus Tail OOD. (B) Signed confidence bias (Conf &minus; Acc) highlighting underconfident bagging versus overconfident boosting under shift.</div>
</div>

<h2>4.5 RQ4: Dataset stratification, hypothesis tests, and collapse predictors</h2>
<p>Table 5 summarizes all 12 benchmarks (noting <code>PhishingWebsites</code> has solely ordinal features, leaving its numeric-noise ECE unchanged at 0.0140). Tables 6 and 7 report Friedman and paired Wilcoxon results. HC3 robust OLS regressions (Figure 6, Appendix Table A1) explain 33.6% of variance in &Delta;ECE and 27.5% in &Delta;NLL: shift severity and higher minority-class share increase error growth, <code>ET</code> significantly cushions both metrics relative to <code>L2-LR</code>, and all three post-hoc calibrators increase &Delta;NLL under shift relative to Unadjusted probabilities.</p>

<div class="table-block">
  <div class="table-caption"><b>Table 5:</b> Per-dataset stratification across all 12 OpenML binary benchmarks (5 seeds each).</div>
  <table>
    <thead><tr><th>Dataset</th><th class="num">Raw (Used)</th><th class="num"><i>d</i></th><th class="num">Min. %</th><th class="num">ID AUC</th><th class="num">ID ECE</th><th class="num">N1 ECE<sub>T</sub></th><th class="num">Tail AUC</th><th class="num">Tail ECE (&Delta;)</th><th class="num">Tail Cov</th></tr></thead>
    <tbody><<T5_ROWS>></tbody>
  </table>
</div>

<div class="figure-block">
  <img src="<<FIG6_URI>>" alt="Figure 6: HC3 OLS Predictors">
  <div class="figure-caption"><b>Figure 6.</b> Standardized HC3 OLS coefficients (95% CIs) predicting shift-induced &Delta;ECE and &Delta;NLL relative to ID baselines.</div>
</div>

<div class="table-block">
  <div class="table-caption"><b>Table 6:</b> Friedman omnibus tests across 6 models and 4 calibrators (dataset-level blocks).</div>
  <table>
    <thead><tr><th>Test</th><th>Regime</th><th>Metric</th><th class="num">Blocks</th><th class="num">&chi;<sup>2</sup><sub>F</sub></th><th class="num"><i>p</i>-value</th></tr></thead>
    <tbody><<T6_FRIEDMAN_ROWS>></tbody>
  </table>
</div>

<div class="table-block">
  <div class="table-caption"><b>Table 7:</b> Paired Wilcoxon signed-rank tests comparing each post-hoc calibrator against Unadjusted (Cliff's &delta; and BH-FDR <i>q</i>-values).</div>
  <table>
    <thead><tr><th>Regime</th><th>Metric</th><th>Comparison</th><th class="num">Base</th><th class="num">Alt.</th><th class="num">Diff.</th><th class="num">Cliff's &delta;</th><th class="num"><i>q</i><sub>BH</sub></th></tr></thead>
    <tbody><<T7_WILCOX_ROWS>></tbody>
  </table>
</div>

<h1><span class="sec-num">5</span>Discussion, recommendations, and threats to validity</h1>
<ol>
  <li><b>Avoid Unregularized Isotonic Regression Under Shift:</b> Boundary clipping saturates 27% to 30% of predictions and severely inflates NLL (+0.156 to +0.347 across shifts). Prefer regularized Temperature Scaling or unadjusted randomized ensembles when drift is plausible.</li>
  <li><b>Re-Weight Conformal Thresholds Under Covariate Shift:</b> Standard ID split conformal quantiles lose 5 to 12 percentage points of coverage under shift; production risk systems should adopt importance-weighted conformal wrappers (<<CITE_TIBSHIRANI>>).</li>
  <li><b>Consider Residual Neural Models for Tail Extrapolation:</b> Although Random Forest and HistGBDT lead ID benchmarks, <code>TabResNet</code> outperformed every tree ensemble on held-out extreme feature tails (0.8880 AUROC, 0.3809 NLL).</li>
</ol>
<p><b>Limitations:</b> Experiments focus on binary classification, apply a 10,000-row stratified cap on 5 large datasets, test single-feature MI-selected tail splits, and evaluate fixed representative hyperparameters rather than expensive per-dataset tuning.</p>

<h1><span class="sec-num">6</span>Open problems and future work</h1>
<ul>
  <li><b>Q1 (Shift-Aware Temperature Shrinkage):</b> Can covariate-distance signals dynamically widen temperature <i>T</i> on OOD points without losing ID sharpness?</li>
  <li><b>Q2 (Adaptive Conformal Under Missingness):</b> How effectively do density-ratio and online adaptive conformal updates stabilize coverage under MCAR/MNAR dropout?</li>
  <li><b>Q3 (Multi-Class &amp; Temporal Drift):</b> Extending this 12-benchmark audit to multi-class enterprise logs and rolling temporal splits will clarify long-horizon drift decay.</li>
</ul>

<h1><span class="sec-num">7</span>Conclusion</h1>
<p>Auditing <<N_EVAL>> evaluations across 12 OpenML benchmarks demonstrates that ID calibration gains do not persist under covariate shift: all 4 calibrators converge statistically in ECE across noise, missingness, and tail shifts, while Isotonic Regression damages NLL through boundary saturation and split conformal 90% coverage drops below nominal targets. Evaluating tail extrapolation, signed confidence bias, selective risk-coverage, and conformal coverage alongside AUROC is essential for reliable tabular ML deployment.</p>

<h1><span class="sec-num"></span>References</h1>
<<REFS_HTML>>

<h1><span class="sec-num">A</span>Appendix: HC3 robust regression estimates and reproducibility</h1>
<p>Table A1 lists full HC3 OLS coefficients from Equation (5). All code, tables, figures, and manuscript builders are available at <a href="<<REPO_URL>>"><code><<REPO_URL>></code></a>.</p>
<div class="table-block">
  <div class="table-caption"><b>Table A1:</b> Full HC3 robust OLS estimates predicting shift-induced &Delta;ECE and &Delta;NLL relative to ID baselines.</div>
  <table>
    <thead><tr><th>Outcome</th><th>Predictor</th><th class="num">&beta;</th><th class="num">SE<sub>HC3</sub></th><th class="num">95% CI</th><th class="num"><i>t</i></th><th class="num"><i>q</i><sub>BH</sub></th></tr></thead>
    <tbody><<A1_OLS_ROWS>></tbody>
  </table>
</div>

</body>
</html>
"""

    repl_html = {
        "<<FONT_FACES>>": build_font_faces(),
        "<<TITLE>>": html.escape(title_str),
        "<<AUTHOR>>": html.escape(AUTHOR_META["name"]),
        "<<AFFIL>>": html.escape(AUTHOR_META["affiliation"]),
        "<<EMAIL>>": html.escape(AUTHOR_META["email"]),
        "<<SCHOLAR_URL>>": html.escape(AUTHOR_META["scholar_url"]),
        "<<REPO_URL>>": html.escape(AUTHOR_META["repo_url"]),
        "<<DATE>>": html.escape(AUTHOR_META["date"]),
        "<<N_SAMPLES>>": f"{cohort['total_samples_used']:,}",
        "<<N_EVAL>>": f"{cohort['n_total_eval_rows']:,}",
        "<<RHO_ID>>": f"{h['spearman_id_unadj_auroc_ece']:.4f}",
        "<<RHO_ID_T>>": f"{h['spearman_id_temp_auroc_ece']:.4f}",
        "<<P_ID_HTML>>": fmt_p(h["spearman_id_unadj_p"]),
        "<<RF_AUC>>": f"{t1_map['RF']['auroc_mean']:.4f}",
        "<<HGB_AUC>>": f"{t1_map['HistGBDT']['auroc_mean']:.4f}",
        "<<HGB_ECE>>": f"{t1_map['HistGBDT']['ece_unadj']:.4f}",
        "<<ISO_ID_SAT>>": f"{h['id_iso_boundary_sat_pct']:.2f}",
        "<<ISO_TAIL_SAT>>": f"{h['tail_iso_boundary_sat_pct']:.2f}",
        "<<TAIL_NLL_U>>": f"{h['tail_nll_unadj']:.4f}",
        "<<TAIL_NLL_ISO>>": f"{h['tail_nll_iso']:.4f}",
        "<<ID_COV>>": f"{h['id_conf_cov_90_temp']:.2f}",
        "<<TAIL_COV>>": f"{h['tail_conf_cov_90_temp']:.2f}",
        "<<MISS_COV>>": f"{h['miss30_conf_cov_90_temp']:.2f}",
        "<<NOISE_COV>>": f"{h['noise1_conf_cov_90_temp']:.2f}",
        "<<TRN_TAIL_AUC>>": f"{t3_map[('TabResNet','Unadjusted')]['auroc_mean']:.4f}",
        "<<TRN_TAIL_ECE>>": f"{t3_map[('TabResNet','Unadjusted')]['ece_15_mean']:.4f}",
        "<<TRN_TAIL_NLL>>": f"{t3_map[('TabResNet','Unadjusted')]['nll_mean']:.4f}",
        "<<T1_ROWS>>": html_rows_t1(),
        "<<T2_ROWS>>": html_rows_t2(),
        "<<T3_ROWS>>": html_rows_t3(),
        "<<T4_ROWS>>": html_rows_t4(),
        "<<T5_ROWS>>": html_rows_t5(),
        "<<T6_FRIEDMAN_ROWS>>": html_rows_t6(),
        "<<T7_WILCOX_ROWS>>": html_rows_t7b(),
        "<<A1_OLS_ROWS>>": html_rows_a1(),
        "<<FIG1_URI>>": fig_uris["fig1"],
        "<<FIG2_URI>>": fig_uris["fig2"],
        "<<FIG3_URI>>": fig_uris["fig3"],
        "<<FIG4_URI>>": fig_uris["fig4"],
        "<<FIG5_URI>>": fig_uris["fig5"],
        "<<FIG6_URI>>": fig_uris["fig6"],
        "<<REFS_HTML>>": refs_html,
        "<<CITE_GUO>>": cite_h("guo2017calibration", "Guo et al., 2017"),
        "<<CITE_OVADIA>>": cite_h("ovadia2019trust", "Ovadia et al., 2019"),
        "<<CITE_GRINSZTAJN>>": cite_h("grinsztajn2022tree", "Grinsztajn et al., 2022"),
        "<<CITE_CHEN>>": cite_h("chen2016xgboost", "Chen and Guestrin, 2016"),
        "<<CITE_BRIER>>": cite_h("brier1950verification", "Brier, 1950"),
        "<<CITE_MURPHY>>": cite_h("murphy1973new", "Murphy, 1973"),
        "<<CITE_PLATT>>": cite_h("platt1999probabilistic", "Platt, 1999"),
        "<<CITE_ZADROZNY>>": cite_h("zadrozny2002transforming", "Zadrozny and Elkan, 2002"),
        "<<CITE_NICULESCU>>": cite_h("niculescu2005predicting", "Niculescu-Mizil and Caruana, 2005"),
        "<<CITE_NAEINI>>": cite_h("naeini2015obtaining", "Naeini et al., 2015"),
        "<<CITE_NIXON>>": cite_h("nixon2019measuring", "Nixon et al., 2019"),
        "<<CITE_BREIMAN>>": cite_h("breiman2001random", "Breiman, 2001"),
        "<<CITE_GEURTS>>": cite_h("geurts2006extremely", "Geurts et al., 2006"),
        "<<CITE_GORISHNIY>>": cite_h("gorishniy2021revisiting", "Gorishniy et al., 2021"),
        "<<CITE_GEIFMAN>>": cite_h("geifman2017selective", "Geifman and El-Yaniv, 2017"),
        "<<CITE_VOVK>>": cite_h("vovk2005algorithmic", "Vovk et al., 2005"),
        "<<CITE_ANGELOPOULOS>>": cite_h("angelopoulos2023conformal", "Angelopoulos and Bates, 2023"),
        "<<CITE_TIBSHIRANI>>": cite_h("tibshirani2019conformal", "Tibshirani et al., 2019"),
        "<<CITE_CLIFF>>": cite_h("cliff1993dominance", "Cliff, 1993"),
        "<<CITE_BH>>": cite_h("benjamini1995fdr", "Benjamini and Hochberg, 1995"),
    }
    html_doc = html_template
    for k, v in repl_html.items():
        html_doc = html_doc.replace(k, v)
    html_path = PAPER_DIR / "paper.html"
    html_path.write_text(html_doc, encoding="utf-8")

    pdf_path = PAPER_DIR / "paper.pdf"
    subprocess.run(
        [
            str(find_browser()),
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
    )
    print(f"[DONE] Built references.bib, paper.tex, paper.html, and {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

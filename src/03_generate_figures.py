"""Generate 6 figures (300 DPI PNG + vector PDF) from tabular calibration experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
RES_DIR = ROOT_DIR / "results"
TABLES_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"

MODEL_COLORS = {
    "L2-LR": "#5C6B73",
    "RF": "#009E73",
    "ET": "#56B4E9",
    "HistGBDT": "#E69F00",
    "XGBoost": "#0072B2",
    "TabResNet": "#CC79A7",
}

CAL_STYLES = {
    "Unadjusted": ("#28211E", "-", "o", 2.1),
    "Temperature": ("#0072B2", "--", "s", 2.1),
    "Platt": ("#009E73", "-.", "^", 2.0),
    "Isotonic": ("#D55E00", ":", "D", 2.1),
}

PRED_LABELS = {
    "noise_sigma": "Gaussian Noise Sigma (std)",
    "miss_rate": "Missingness Rate (std)",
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


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1(t1_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    offsets = {
        "L2-LR": (8, -10),
        "RF": (8, 5),
        "ET": (8, -10),
        "HistGBDT": (-12, 9),
        "XGBoost": (8, 6),
        "TabResNet": (8, -11),
    }
    for _, r in t1_df.iterrows():
        m = r["model"]
        c = MODEL_COLORS[m]
        ax1.scatter(r["ece_unadj"], r["auroc_mean"], color=c, s=95, marker="o", zorder=4)
        ax1.scatter(r["ece_temp"], r["auroc_mean"], color=c, s=75, marker="s", facecolors="none", linewidths=1.8, zorder=4)
        ax1.annotate(
            "",
            xy=(r["ece_temp"], r["auroc_mean"]),
            xytext=(r["ece_unadj"], r["auroc_mean"]),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.2, alpha=0.8),
            zorder=3,
        )
        dx, dy = offsets.get(m, (7, 5))
        ax1.annotate(
            m,
            xy=(max(r["ece_unadj"], r["ece_temp"]), r["auroc_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
        )

    ax1.scatter([], [], color="#444444", s=70, marker="o", label="Unadjusted")
    ax1.scatter([], [], color="#444444", s=60, marker="s", facecolors="none", linewidths=1.6, label="Temperature Scaled")
    ax1.set_xlabel("In-Distribution ECE-15 (Lower is Better)")
    ax1.set_ylabel("In-Distribution AUROC (Higher is Better)")
    ax1.set_title("(A) Discrimination vs. Calibration (Arrows: Temp. Scaling)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    # Panel B: Compute (mean train sec, log) vs Temperature-scaled NLL
    b_offsets = {
        "L2-LR": (8, -3),
        "ET": (-26, 2),
        "HistGBDT": (-56, -10),
        "XGBoost": (9, -8),
        "RF": (9, 8),
        "TabResNet": (-34, -15),
    }
    for _, r in t1_df.iterrows():
        m = r["model"]
        c = MODEL_COLORS[m]
        ax2.scatter(r["train_time_sec"], r["nll_unadj"], color=c, s=85, marker="o", zorder=4)
        ax2.scatter(r["train_time_sec"], r["nll_temp"], color=c, s=70, marker="s", facecolors="none", linewidths=1.7, zorder=4)
        ax2.plot([r["train_time_sec"], r["train_time_sec"]], [r["nll_unadj"], r["nll_temp"]], color=c, linestyle=":", lw=1.1)
        dx, dy = b_offsets.get(m, (6, -4))
        ax2.annotate(m, xy=(r["train_time_sec"], r["nll_temp"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(0.025, 9.5)
    ax2.set_ylim(0.296, 0.366)
    ax2.set_xlabel("Mean Training Time per Fold (Seconds, Log Scale)")
    ax2.set_ylabel("In-Distribution NLL (Lower is Better)")
    ax2.set_title("(B) Compute Cost vs. Proper Scoring Rule (NLL)")
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "fig1_auroc_vs_calibration")


def make_fig2(t2_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    order = ["ID", "Noise_0.25", "Noise_0.50", "Noise_1.00", "Noise_1.50", "Miss_0.15", "Miss_0.30", "Miss_0.45"]
    labels = ["ID", "N 0.25", "N 0.50", "N 1.00", "N 1.50", "M 15%", "M 30%", "M 45%"]
    x = np.arange(len(order))

    for metric, ax, ylabel, title in [
        ("ece_15_mean", ax1, "Mean ECE-15 (Lower is Better)", "(A) Calibration Error (ECE-15) Under Shift"),
        ("nll_mean", ax2, "Mean Negative Log-Likelihood (NLL)", "(B) Proper Scoring Loss (NLL) Under Shift"),
    ]:
        for cal, (color, ls, marker, lw) in CAL_STYLES.items():
            sub = t2_df[(t2_df["calibrator"] == cal) & (t2_df["regime"].isin(order))].set_index("regime").loc[order]
            ax.plot(x, sub[metric].to_numpy(), color=color, linestyle=ls, marker=marker, markersize=5.5, linewidth=lw, label=cal)
        ax.axvline(4.5, color="#8D99AE", linestyle="--", linewidth=1.0)
        ax.text(2.0, ax.get_ylim()[1] * 0.96, "Gaussian Noise", ha="center", fontsize=7.6, color="#555555")
        ax.text(6.0, ax.get_ylim()[1] * 0.96, "Missingness", ha="center", fontsize=7.6, color="#555555")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax1.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")
    ax2.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")
    fig.tight_layout()
    save_fig(fig, "fig2_calibrator_shift_curves")


def make_fig3(t5_df: pd.DataFrame, t3_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    sub_t = t5_df.dropna(subset=["tail_ece_unadj"]).sort_values("tail_delta_ece_unadj", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(sub_t))
    for i, r in sub_t.iterrows():
        ax1.plot([r["id_ece_unadj"], r["tail_ece_unadj"]], [i, i], color="#ADB5BD", lw=2.0, zorder=2)
        ax1.scatter([r["id_ece_unadj"]], [i], color="#009E73", s=65, zorder=3, label="ID ECE-15" if i == 0 else "")
        ax1.scatter([r["tail_ece_unadj"]], [i], color="#D55E00", s=65, zorder=3, label="Tail OOD ECE-15" if i == 0 else "")
        ax1.text(max(r["id_ece_unadj"], r["tail_ece_unadj"]) + 0.008, i, f"{r['tail_delta_ece_unadj']:+.3f}", va="center", fontsize=7.5, color="#222222")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub_t["dataset"])
    ax1.set_xlim(0, max(sub_t["tail_ece_unadj"].max(), sub_t["id_ece_unadj"].max()) + 0.06)
    ax1.set_xlabel("Mean Unadjusted ECE-15 Across 6 Models")
    ax1.set_title("(A) Natural Feature-Tail Shift (Central 80% -> 20% Tails)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    # Panel B: Heatmap Model x Calibrator Tail OOD NLL
    models = ["L2-LR", "RF", "ET", "HistGBDT", "XGBoost", "TabResNet"]
    cals = ["Unadjusted", "Temperature", "Platt", "Isotonic"]
    piv = t3_df.pivot(index="model", columns="calibrator", values="nll_mean").loc[models, cals]
    mat = piv.to_numpy(dtype=float)
    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(np.arange(len(cals)))
    ax2.set_yticks(np.arange(len(models)))
    ax2.set_xticklabels(cals, rotation=20, ha="right")
    ax2.set_yticklabels(models)
    mid = (float(np.nanmin(mat)) + float(np.nanmax(mat))) / 2.0
    for r_i in range(len(models)):
        for c_i in range(len(cals)):
            v = mat[r_i, c_i]
            tc = "white" if v > mid + 0.08 * (np.nanmax(mat) - np.nanmin(mat)) else "#1A1A1A"
            ax2.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax2, pad=0.03, fraction=0.045)
    cbar.set_label("Tail OOD NLL (Lower is Better)", fontsize=8.5)
    ax2.set_title("(B) Natural Tail OOD NLL: Model x Calibrator")

    fig.tight_layout()
    save_fig(fig, "fig3_natural_tail_shift")


def make_fig4(rc_df: pd.DataFrame, t4_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    reg_styles = [
        ("ID", "ID", "#009E73", "-"),
        ("Noise_1.00", "Noise (sigma=1.0)", "#E69F00", "--"),
        ("Miss_0.30", "Missingness (30%)", "#0072B2", "-."),
        ("Tail_OOD", "Natural Tail OOD", "#D55E00", ":"),
    ]
    for reg, lbl, col, ls in reg_styles:
        sub = rc_df[rc_df["regime"] == reg].groupby("coverage")["mean_risk"].mean().reset_index()
        if len(sub) == 0:
            continue
        ax1.plot(sub["coverage"] * 100.0, sub["mean_risk"] * 100.0, color=col, linestyle=ls, lw=2.2, label=lbl)
    ax1.set_xlabel("Coverage (% of Predictions Accepted)")
    ax1.set_ylabel("Selective Classification Error Rate (%)")
    ax1.set_title("(A) Pooled Risk-Coverage Curves (Temp. Scaled)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    models = ["L2-LR", "RF", "ET", "HistGBDT", "XGBoost", "TabResNet"]
    x = np.arange(len(models))
    width = 0.20
    for idx, (reg, lbl, col, _) in enumerate(reg_styles):
        sub = t4_df[t4_df["regime"] == reg].set_index("model").loc[models]
        ax2.bar(x + (idx - 1.5) * width, sub["conformal_cov_90"].to_numpy() * 100.0, width=width, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax2.axhline(90.0, color="#222222", linestyle="--", lw=1.2, label="90% Target")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=18, ha="right")
    ax2.set_ylim(55, 106)
    ax2.set_ylabel("Empirical Conformal Coverage (%)")
    ax2.set_title("(B) Split Conformal 90% Coverage Under Shift")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    fig.tight_layout()
    save_fig(fig, "fig4_selective_and_conformal")


def make_fig5(rel_df: pd.DataFrame, df_all: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#666666", lw=1.2, label="Perfect Calibration")
    curves = [
        ("ID", "Unadjusted", "ID: Unadjusted", "#009E73", "-", "o"),
        ("Tail_OOD", "Unadjusted", "Tail OOD: Unadjusted", "#28211E", "-", "s"),
        ("Tail_OOD", "Temperature", "Tail OOD: Temperature", "#0072B2", "--", "^"),
        ("Tail_OOD", "Isotonic", "Tail OOD: Isotonic", "#D55E00", ":", "D"),
    ]
    for reg, cal, lbl, col, ls, mk in curves:
        sub = rel_df[(rel_df["regime"] == reg) & (rel_df["calibrator"] == cal)]
        agg = sub.groupby("bin").agg(count=("count", "sum"), p_w=("mean_pred", lambda s: np.average(s, weights=sub.loc[s.index, "count"]) if sub.loc[s.index, "count"].sum() > 0 else np.nan), y_w=("emp_pos_rate", lambda s: np.average(s, weights=sub.loc[s.index, "count"]) if sub.loc[s.index, "count"].sum() > 0 else np.nan)).dropna()
        agg = agg[agg["count"] >= 20]
        ax1.plot(agg["p_w"], agg["y_w"], color=col, linestyle=ls, marker=mk, markersize=4.5, lw=1.9, label=lbl)

    ax1.set_xlabel("Mean Predicted Positive Probability")
    ax1.set_ylabel("Empirical Positive Fraction")
    ax1.set_title("(A) Pooled Reliability Diagrams (ID vs. Tail OOD)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    models = ["L2-LR", "RF", "ET", "HistGBDT", "XGBoost", "TabResNet"]
    x = np.arange(len(models))
    w = 0.25
    for idx, (reg, lbl, col) in enumerate([
        ("ID", "ID (Unadj.)", "#009E73"),
        ("Noise_1.00", "Noise 1.0 (Unadj.)", "#E69F00"),
        ("Tail_OOD", "Tail OOD (Unadj.)", "#D55E00"),
    ]):
        sub = df_all[(df_all["regime"] == reg) & (df_all["calibrator"] == "Unadjusted")]
        vals = [float(sub[sub["model"] == m]["signed_conf_bias"].mean()) for m in models]
        ax2.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax2.axhline(0.0, color="#222222", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=18, ha="right")
    ax2.set_ylabel("Signed Confidence Bias (Conf - Acc)")
    ax2.set_title("(B) Overconfidence (>0) vs. Underconfidence (<0)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    fig.tight_layout()
    save_fig(fig, "fig5_reliability_and_bias")


def make_fig6(metrics: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    for ax, key, title in [
        (ax1, "delta_ece", f"(A) Predictors of Shift Delta ECE (Adj. R^2 = {metrics['hc3_regressions']['delta_ece']['adj_r2']:.3f})"),
        (ax2, "delta_nll", f"(B) Predictors of Shift Delta NLL (Adj. R^2 = {metrics['hc3_regressions']['delta_nll']['adj_r2']:.3f})"),
    ]:
        preds = metrics["hc3_regressions"][key]["predictors"][::-1]
        y = np.arange(len(preds))
        ax.axvline(0.0, color="#333333", linestyle="--", lw=1.1, zorder=1)
        for i, p in enumerate(preds):
            b = p["beta"]
            lo = b - p["ci_low"]
            hi = p["ci_high"] - b
            col = "#D55E00" if (p["q_bh"] < 0.05 and b > 0) else ("#0072B2" if (p["q_bh"] < 0.05 and b < 0) else "#7A869A")
            ax.errorbar(b, i, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=3.0, markersize=5.5, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([PRED_LABELS.get(p["feature"], p["feature"]) for p in preds], fontsize=7.9)
        ax.set_xlabel("Dataset-Clustered OLS Coef. (95% CI, df=11)")
        ax.set_title(title)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "fig6_collapse_predictors")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    metrics = json.loads((RES_DIR / "metrics.json").read_text(encoding="utf-8"))
    t1_df = pd.read_csv(TABLES_DIR / "table1_id_leaderboard.csv")
    t2_df = pd.read_csv(TABLES_DIR / "table2_calibrators_shift.csv")
    t3_df = pd.read_csv(TABLES_DIR / "table3_model_x_calibrator_tail.csv")
    t4_df = pd.read_csv(TABLES_DIR / "table4_selective_and_conformal.csv")
    t5_df = pd.read_csv(TABLES_DIR / "table5_dataset_stratification.csv")
    rel_df = pd.read_csv(PROC_DIR / "reliability_bins.csv")
    rc_df = pd.read_csv(PROC_DIR / "risk_coverage_curves.csv")
    df_all = pd.concat([
        pd.read_csv(PROC_DIR / "experiment_runs.csv"),
        pd.read_csv(PROC_DIR / "tail_shift_runs.csv"),
    ], ignore_index=True)

    make_fig1(t1_df)
    make_fig2(t2_df)
    make_fig3(t5_df, t3_df)
    make_fig4(rc_df, t4_df)
    make_fig5(rel_df, df_all)
    make_fig6(metrics)
    print(f"[DONE] Saved all 6 figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()

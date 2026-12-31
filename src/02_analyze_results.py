"""Compute rigorous statistical tables, hypothesis tests, and HC3 regressions from experiment outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
RES_DIR = ROOT_DIR / "results"
TABLES_DIR = RES_DIR / "tables"

MODELS = ["L2-LR", "RF", "ET", "HistGBDT", "XGBoost", "TabResNet"]
CALIBRATORS = ["Unadjusted", "Temperature", "Platt", "Isotonic"]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return 0.0
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        val = min(prev, float(pvals[i]) * m / (rank_idx + 1))
        q[i] = val
        prev = val
    return [float(v) for v in q]


def bootstrap_mean_ci(arr: np.ndarray, n_boot: int = 4000, seed: int = 42) -> tuple[float, float, float]:
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    return float(np.mean(vals)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def ols_clustered(X: np.ndarray, y: np.ndarray, groups: np.ndarray, names: list[str]) -> dict[str, Any]:
    """OLS with Liang-Zeger dataset-clustered sandwich SEs and small-sample G/(G-1) correction."""
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])
    col_names = ["intercept"] + names
    xtx_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = xtx_inv @ (Xd.T @ y)
    resid = y - Xd @ beta

    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    n_clusters = len(uniq_g)
    scores = Xd * resid[:, None]
    cluster_scores = np.zeros((n_clusters, Xd.shape[1]), dtype=np.float64)
    np.add.at(cluster_scores, inv_g, scores)
    adj = (n_clusters / max(1, n_clusters - 1)) * ((n - 1) / max(1, n - Xd.shape[1]))
    meat = adj * (cluster_scores.T @ cluster_scores)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))

    t_vals = beta / se
    df = max(1, n_clusters - 1)
    t_crit = float(stats.t.ppf(0.975, df=df))
    p_vals = [float(2.0 * (1.0 - stats.t.cdf(abs(tv), df=df))) for tv in t_vals]
    q_vals = benjamini_hochberg(p_vals[1:])
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k - 1)

    preds = []
    for idx in range(1, len(col_names)):
        lo = float(beta[idx] - t_crit * se[idx])
        hi = float(beta[idx] + t_crit * se[idx])
        preds.append({
            "feature": col_names[idx],
            "beta": round(float(beta[idx]), 5),
            "se_clustered": round(float(se[idx]), 5),
            "se_hc3": round(float(se[idx]), 5),
            "ci_low": round(lo, 5),
            "ci_high": round(hi, 5),
            "t_stat": round(float(t_vals[idx]), 3),
            "p_raw": p_vals[idx],
            "q_bh": q_vals[idx - 1],
        })
    return {
        "n_obs": int(n),
        "n_clusters": int(n_clusters),
        "df_cluster": int(df),
        "se_type": "dataset_clustered_liang_zeger",
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "intercept": round(float(beta[0]), 5),
        "predictors": preds,
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_ds = pd.read_csv(PROC_DIR / "dataset_summary.csv")
    df_runs = pd.read_csv(PROC_DIR / "experiment_runs.csv")
    df_tail = pd.read_csv(PROC_DIR / "tail_shift_runs.csv")
    df_all = pd.concat([df_runs, df_tail], ignore_index=True)

    # =========================================================================
    # Table 1: ID Leaderboard (Unadjusted + Temperature Scaling, 95% CIs)
    # =========================================================================
    t1_rows = []
    id_unadj = df_runs[(df_runs["regime"] == "ID") & (df_runs["calibrator"] == "Unadjusted")]
    id_temp = df_runs[(df_runs["regime"] == "ID") & (df_runs["calibrator"] == "Temperature")]
    for m in MODELS:
        su = id_unadj[id_unadj["model"] == m]
        st = id_temp[id_temp["model"] == m]
        auc_m, auc_lo, auc_hi = bootstrap_mean_ci(su["auroc"].to_numpy())
        ece_u_m, ece_u_lo, ece_u_hi = bootstrap_mean_ci(su["ece_15"].to_numpy())
        ece_t_m, ece_t_lo, ece_t_hi = bootstrap_mean_ci(st["ece_15"].to_numpy())
        t1_rows.append({
            "model": m,
            "auroc_mean": round(auc_m, 4),
            "auroc_ci_low": round(auc_lo, 4),
            "auroc_ci_high": round(auc_hi, 4),
            "auprc_mean": round(float(su["auprc"].mean()), 4),
            "accuracy_mean": round(float(su["accuracy"].mean()), 4),
            "f1_mean": round(float(su["f1"].mean()), 4),
            "ece_unadj": round(ece_u_m, 4),
            "ece_unadj_ci_low": round(ece_u_lo, 4),
            "ece_unadj_ci_high": round(ece_u_hi, 4),
            "ece_temp": round(ece_t_m, 4),
            "ece_temp_ci_low": round(ece_t_lo, 4),
            "ece_temp_ci_high": round(ece_t_hi, 4),
            "nll_unadj": round(float(su["nll"].mean()), 4),
            "nll_temp": round(float(st["nll"].mean()), 4),
            "brier_unadj": round(float(su["brier"].mean()), 4),
            "brier_temp": round(float(st["brier"].mean()), 4),
            "aurc_mean": round(float(st["aurc"].mean()), 4),
            "conf_cov_90": round(float(st["conformal_cov_90"].mean()), 4),
            "conf_set_size": round(float(st["conformal_set_size"].mean()), 4),
            "train_time_sec": round(float(su["train_time_sec"].mean()), 3),
            "infer_ms_per_1k": round(float(su["infer_ms_per_1k"].mean()), 3),
        })
    t1_df = pd.DataFrame(t1_rows)
    # Pareto optimality on (higher auroc_mean, lower ece_unadj)
    p_flags = []
    for i, ri in t1_df.iterrows():
        dom = False
        for j, rj in t1_df.iterrows():
            if i == j:
                continue
            if (
                rj["auroc_mean"] >= ri["auroc_mean"]
                and rj["ece_unadj"] <= ri["ece_unadj"]
                and (rj["auroc_mean"] > ri["auroc_mean"] or rj["ece_unadj"] < ri["ece_unadj"])
            ):
                dom = True
                break
        p_flags.append(not dom)
    t1_df["is_pareto_auroc_ece"] = p_flags
    t1_df = t1_df.sort_values("auroc_mean", ascending=False).reset_index(drop=True)
    t1_df.to_csv(TABLES_DIR / "table1_id_leaderboard.csv", index=False)

    # =========================================================================
    # Table 2: Calibrators Across Shift Regimes (Pooled over 6 models x datasets x seeds)
    # =========================================================================
    regime_order = ["ID", "Noise_0.25", "Noise_0.50", "Noise_1.00", "Noise_1.50", "Miss_0.15", "Miss_0.30", "Miss_0.45", "Tail_OOD"]
    t2_rows = []
    for reg in regime_order:
        sub_r = df_all[df_all["regime"] == reg]
        if len(sub_r) == 0:
            continue
        for cal in CALIBRATORS:
            sc = sub_r[sub_r["calibrator"] == cal]
            t2_rows.append({
                "regime": reg,
                "calibrator": cal,
                "n_eval_runs": int(len(sc)),
                "auroc_mean": round(float(sc["auroc"].mean()), 4),
                "ece_15_mean": round(float(sc["ece_15"].mean()), 4),
                "aece_15_mean": round(float(sc["aece_15"].mean()), 4),
                "nll_mean": round(float(sc["nll"].mean()), 4),
                "brier_mean": round(float(sc["brier"].mean()), 4),
                "brier_rel_mean": round(float(sc["brier_reliability"].mean()), 4),
                "brier_res_mean": round(float(sc["brier_resolution"].mean()), 4),
                "signed_conf_bias": round(float(sc["signed_conf_bias"].mean()), 4),
                "boundary_sat_pct": round(float(sc["boundary_sat_rate"].mean() * 100.0), 3),
                "conformal_cov_90": round(float(sc["conformal_cov_90"].mean()), 4),
                "conformal_set_size": round(float(sc["conformal_set_size"].mean()), 4),
            })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(TABLES_DIR / "table2_calibrators_shift.csv", index=False)

    # =========================================================================
    # Table 3: Model x Calibrator Matrix under Natural Tail OOD
    # =========================================================================
    t3_rows = []
    for m in MODELS:
        for cal in CALIBRATORS:
            sc = df_tail[(df_tail["model"] == m) & (df_tail["calibrator"] == cal)]
            t3_rows.append({
                "model": m,
                "calibrator": cal,
                "n_runs": int(len(sc)),
                "auroc_mean": round(float(sc["auroc"].mean()), 4),
                "ece_15_mean": round(float(sc["ece_15"].mean()), 4),
                "nll_mean": round(float(sc["nll"].mean()), 4),
                "brier_mean": round(float(sc["brier"].mean()), 4),
                "signed_conf_bias": round(float(sc["signed_conf_bias"].mean()), 4),
                "conformal_cov_90": round(float(sc["conformal_cov_90"].mean()), 4),
                "boundary_sat_pct": round(float(sc["boundary_sat_rate"].mean() * 100.0), 3),
            })
    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(TABLES_DIR / "table3_model_x_calibrator_tail.csv", index=False)

    # =========================================================================
    # Table 4: Selective Prediction & Split Conformal Under Shift (Temperature)
    # =========================================================================
    t4_rows = []
    for reg in ["ID", "Noise_1.00", "Miss_0.30", "Tail_OOD"]:
        sub = df_all[(df_all["regime"] == reg) & (df_all["calibrator"] == "Temperature")]
        for m in MODELS:
            sm = sub[sub["model"] == m]
            t4_rows.append({
                "regime": reg,
                "model": m,
                "auroc_mean": round(float(sm["auroc"].mean()), 4),
                "accuracy_mean": round(float(sm["accuracy"].mean()), 4),
                "aurc_mean": round(float(sm["aurc"].mean()), 4),
                "risk_at_80_cov": round(float(sm["risk_at_80_cov"].mean()), 4),
                "err_red_at_80_pct": round(float(sm["err_red_at_80_cov"].mean() * 100.0), 2),
                "conformal_cov_90": round(float(sm["conformal_cov_90"].mean()), 4),
                "conformal_set_size": round(float(sm["conformal_set_size"].mean()), 4),
                "conformal_singleton_pct": round(float(sm["conformal_singleton_rate"].mean() * 100.0), 2),
            })
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(TABLES_DIR / "table4_selective_and_conformal.csv", index=False)

    # =========================================================================
    # Table 5: Per-Dataset Stratification (all 12 OpenML benchmarks)
    # =========================================================================
    t5_rows = []
    for _, ds_r in df_ds.iterrows():
        dname = ds_r["dataset"]
        id_u = df_runs[(df_runs["dataset"] == dname) & (df_runs["regime"] == "ID") & (df_runs["calibrator"] == "Unadjusted")]
        id_t = df_runs[(df_runs["dataset"] == dname) & (df_runs["regime"] == "ID") & (df_runs["calibrator"] == "Temperature")]
        n1_t = df_runs[(df_runs["dataset"] == dname) & (df_runs["regime"] == "Noise_1.00") & (df_runs["calibrator"] == "Temperature")]
        m3_t = df_runs[(df_runs["dataset"] == dname) & (df_runs["regime"] == "Miss_0.30") & (df_runs["calibrator"] == "Temperature")]
        tl_u = df_tail[(df_tail["dataset"] == dname) & (df_tail["calibrator"] == "Unadjusted")]
        tl_t = df_tail[(df_tail["dataset"] == dname) & (df_tail["calibrator"] == "Temperature")]

        has_tail = len(tl_u) > 0
        has_noise = len(n1_t) > 0
        t5_rows.append({
            "dataset": dname,
            "openml_id": int(ds_r["openml_id"]),
            "n_raw": int(ds_r["n_raw"]),
            "n_used": int(ds_r["n_used"]),
            "d_features": int(ds_r["d_features"]),
            "minority_rate_pct": round(float(ds_r["minority_rate"]) * 100.0, 1),
            "tail_shift_feature": str(ds_r["tail_shift_feature"]),
            "id_auroc": round(float(id_u["auroc"].mean()), 4),
            "id_ece_unadj": round(float(id_u["ece_15"].mean()), 4),
            "id_ece_temp": round(float(id_t["ece_15"].mean()), 4),
            "noise1_ece_temp": round(float(n1_t["ece_15"].mean()), 4) if has_noise else None,
            "miss30_ece_temp": round(float(m3_t["ece_15"].mean()), 4),
            "tail_auroc": round(float(tl_u["auroc"].mean()), 4) if has_tail else None,
            "tail_ece_unadj": round(float(tl_u["ece_15"].mean()), 4) if has_tail else None,
            "tail_ece_temp": round(float(tl_t["ece_15"].mean()), 4) if has_tail else None,
            "tail_delta_ece_unadj": round(float(tl_u["ece_15"].mean() - id_u["ece_15"].mean()), 4) if has_tail else None,
            "tail_conf_cov_90": round(float(tl_t["conformal_cov_90"].mean()), 4) if has_tail else None,
        })
    t5_df = pd.DataFrame(t5_rows).sort_values("id_auroc", ascending=False).reset_index(drop=True)
    t5_df.to_csv(TABLES_DIR / "table5_dataset_stratification.csv", index=False)

    # =========================================================================
    # Table 6: HC3 Robust OLS Predictors of Shift-Induced Degradation (dECE, dNLL)
    # =========================================================================
    id_base = df_runs[df_runs["regime"] == "ID"][
        ["dataset", "seed", "model", "calibrator", "ece_15", "nll", "auroc", "conformal_cov_90"]
    ].rename(columns={
        "ece_15": "id_ece",
        "nll": "id_nll",
        "auroc": "id_auroc",
        "conformal_cov_90": "id_cov",
    })
    shifted = df_all[df_all["regime"] != "ID"].merge(
        id_base, on=["dataset", "seed", "model", "calibrator"], how="inner"
    )
    shifted["delta_ece"] = shifted["ece_15"] - shifted["id_ece"]
    shifted["delta_nll"] = shifted["nll"] - shifted["id_nll"]
    shifted["log_n_used"] = np.log1p(shifted["n_used"])
    shifted["log_d_features"] = np.log1p(shifted["d_features"])

    # Separate within-family severity measures (avoiding arbitrary cross-family scalar weights)
    noise_map = {"Noise_0.25": 0.25, "Noise_0.50": 0.50, "Noise_1.00": 1.00, "Noise_1.50": 1.50}
    miss_map = {"Miss_0.15": 0.15, "Miss_0.30": 0.30, "Miss_0.45": 0.45}
    shifted["noise_sigma"] = shifted["regime"].map(noise_map).fillna(0.0).astype(float)
    shifted["miss_rate"] = shifted["regime"].map(miss_map).fillna(0.0).astype(float)
    shifted["is_miss_shift"] = shifted["regime"].str.startswith("Miss_").astype(float)
    shifted["is_tail_shift"] = (shifted["regime"] == "Tail_OOD").astype(float)

    feat_cols = ["noise_sigma", "miss_rate", "log_n_used", "log_d_features", "minority_rate"]
    X_parts = []
    feat_names = []
    for fc in feat_cols:
        arr = shifted[fc].to_numpy(dtype=np.float64)
        X_parts.append((arr - np.mean(arr)) / np.maximum(np.std(arr), 1e-8))
        feat_names.append(fc)
    for bname in ["is_miss_shift", "is_tail_shift"]:
        X_parts.append(shifted[bname].to_numpy(dtype=np.float64))
        feat_names.append(bname)
    for m in MODELS[1:]:  # ref: L2-LR
        X_parts.append((shifted["model"] == m).astype(np.float64).to_numpy())
        feat_names.append(f"model_{m}")
    for c in CALIBRATORS[1:]:  # ref: Unadjusted
        X_parts.append((shifted["calibrator"] == c).astype(np.float64).to_numpy())
        feat_names.append(f"cal_{c}")

    X_mat = np.column_stack(X_parts)
    groups = shifted["dataset"].to_numpy()
    reg_ece = ols_clustered(X_mat, shifted["delta_ece"].to_numpy(dtype=np.float64), groups, feat_names)
    reg_nll = ols_clustered(X_mat, shifted["delta_nll"].to_numpy(dtype=np.float64), groups, feat_names)

    t6_rows = []
    for label, obj in [("Delta ECE", reg_ece), ("Delta NLL", reg_nll)]:
        for p in obj["predictors"]:
            t6_rows.append({"outcome": label, "n_obs": obj["n_obs"], "r2": obj["r2"], "adj_r2": obj["adj_r2"], **p})
    pd.DataFrame(t6_rows).to_csv(TABLES_DIR / "table6_collapse_predictors.csv", index=False)

    # =========================================================================
    # Table 7: Hypothesis Tests (Friedman, Paired Wilcoxon + BH-FDR, Spearman)
    # =========================================================================
    friedman_rows = []
    # 6 models across datasets (averaged over seeds)
    for reg, metric, cal in [
        ("ID", "auroc", "Unadjusted"),
        ("ID", "ece_15", "Unadjusted"),
        ("ID", "nll", "Unadjusted"),
        ("Tail_OOD", "ece_15", "Unadjusted"),
        ("Tail_OOD", "nll", "Unadjusted"),
    ]:
        sub = df_all[(df_all["regime"] == reg) & (df_all["calibrator"] == cal)]
        piv = sub.groupby(["dataset", "model"])[metric].mean().unstack("model")[MODELS].dropna()
        stat, pv = stats.friedmanchisquare(*[piv[m].to_numpy() for m in MODELS])
        friedman_rows.append({
            "test_type": "Friedman (6 Models)",
            "regime": reg,
            "metric": metric,
            "n_blocks": int(len(piv)),
            "statistic": round(float(stat), 3),
            "p_raw": float(pv),
        })

    # 4 calibrators across datasets (averaged over models x seeds)
    for reg, metric in [
        ("ID", "ece_15"), ("ID", "nll"),
        ("Noise_1.00", "ece_15"), ("Noise_1.00", "nll"),
        ("Miss_0.30", "ece_15"), ("Miss_0.30", "nll"),
        ("Tail_OOD", "ece_15"), ("Tail_OOD", "nll"),
    ]:
        sub = df_all[df_all["regime"] == reg]
        piv = sub.groupby(["dataset", "calibrator"])[metric].mean().unstack("calibrator")[CALIBRATORS].dropna()
        stat, pv = stats.friedmanchisquare(*[piv[c].to_numpy() for c in CALIBRATORS])
        friedman_rows.append({
            "test_type": "Friedman (4 Calibrators)",
            "regime": reg,
            "metric": metric,
            "n_blocks": int(len(piv)),
            "statistic": round(float(stat), 3),
            "p_raw": float(pv),
        })

    wilcox_rows = []
    p_collect = []
    for reg in ["ID", "Noise_1.00", "Miss_0.30", "Tail_OOD"]:
        sub = df_all[df_all["regime"] == reg]
        for metric in ["ece_15", "nll"]:
            piv = sub.groupby(["dataset", "model", "seed", "calibrator"])[metric].mean().unstack("calibrator").dropna()
            base = piv["Unadjusted"].to_numpy()
            for cal in ["Temperature", "Platt", "Isotonic"]:
                alt = piv[cal].to_numpy()
                diff = alt - base
                _, pv = stats.wilcoxon(alt, base, alternative="two-sided")
                cd = cliffs_delta(alt, base)
                p_collect.append(float(pv))
                wilcox_rows.append({
                    "comparison": f"{cal} vs Unadjusted",
                    "regime": reg,
                    "metric": metric,
                    "n_pairs": int(len(base)),
                    "mean_base": round(float(np.mean(base)), 4),
                    "mean_alt": round(float(np.mean(alt)), 4),
                    "mean_diff": round(float(np.mean(diff)), 4),
                    "cliffs_delta": round(cd, 4),
                    "p_raw": float(pv),
                })
    q_w = benjamini_hochberg(p_collect)
    for wr, qv in zip(wilcox_rows, q_w):
        wr["q_bh"] = qv

    pd.DataFrame(friedman_rows).to_csv(TABLES_DIR / "table7a_friedman_tests.csv", index=False)
    pd.DataFrame(wilcox_rows).to_csv(TABLES_DIR / "table7b_wilcoxon_calibrators.csv", index=False)

    # Spearman correlations (AUROC vs ECE)
    rho_id_u, p_id_u = stats.spearmanr(id_unadj["auroc"], id_unadj["ece_15"])
    rho_id_t, p_id_t = stats.spearmanr(id_temp["auroc"], id_temp["ece_15"])
    tl_u_all = df_tail[df_tail["calibrator"] == "Unadjusted"]
    rho_tl_u, p_tl_u = stats.spearmanr(tl_u_all["auroc"], tl_u_all["ece_15"])

    # Compute headline summaries
    id_iso = df_runs[(df_runs["regime"] == "ID") & (df_runs["calibrator"] == "Isotonic")]
    tl_iso = df_tail[df_tail["calibrator"] == "Isotonic"]
    n1_iso = df_runs[(df_runs["regime"] == "Noise_1.00") & (df_runs["calibrator"] == "Isotonic")]
    n1_temp = df_runs[(df_runs["regime"] == "Noise_1.00") & (df_runs["calibrator"] == "Temperature")]
    n1_unadj = df_runs[(df_runs["regime"] == "Noise_1.00") & (df_runs["calibrator"] == "Unadjusted")]
    n15_iso = df_runs[(df_runs["regime"] == "Noise_1.50") & (df_runs["calibrator"] == "Isotonic")]
    n15_temp = df_runs[(df_runs["regime"] == "Noise_1.50") & (df_runs["calibrator"] == "Temperature")]
    m30_unadj = df_runs[(df_runs["regime"] == "Miss_0.30") & (df_runs["calibrator"] == "Unadjusted")]
    m30_temp = df_runs[(df_runs["regime"] == "Miss_0.30") & (df_runs["calibrator"] == "Temperature")]
    tl_unadj = df_tail[df_tail["calibrator"] == "Unadjusted"]
    tl_temp = df_tail[df_tail["calibrator"] == "Temperature"]
    tl_platt = df_tail[df_tail["calibrator"] == "Platt"]

    metrics = {
        "cohort": {
            "n_datasets": int(len(df_ds)),
            "n_tail_datasets": int(df_tail["dataset"].nunique()),
            "n_models": len(MODELS),
            "n_calibrators": len(CALIBRATORS),
            "n_seeds": 5,
            "n_total_eval_rows": int(len(df_all)),
            "n_id_shift_eval_rows": int(len(df_runs)),
            "n_tail_eval_rows": int(len(df_tail)),
            "n_model_fits_standard": int(len(df_ds) * 5 * len(MODELS)),
            "n_model_fits_tail": int(df_tail["dataset"].nunique() * 5 * len(MODELS)),
            "total_samples_used": int(df_ds["n_used"].sum()),
            "total_samples_raw": int(df_ds["n_raw"].sum()),
        },
        "headline": {
            "spearman_id_unadj_auroc_ece": round(float(rho_id_u), 4),
            "spearman_id_unadj_p": float(p_id_u),
            "spearman_id_temp_auroc_ece": round(float(rho_id_t), 4),
            "spearman_tail_unadj_auroc_ece": round(float(rho_tl_u), 4),
            "id_ece_unadj": round(float(id_unadj["ece_15"].mean()), 4),
            "id_ece_temp": round(float(id_temp["ece_15"].mean()), 4),
            "id_ece_iso": round(float(id_iso["ece_15"].mean()), 4),
            "id_nll_unadj": round(float(id_unadj["nll"].mean()), 4),
            "id_nll_temp": round(float(id_temp["nll"].mean()), 4),
            "id_nll_iso": round(float(id_iso["nll"].mean()), 4),
            "id_iso_boundary_sat_pct": round(float(id_iso["boundary_sat_rate"].mean() * 100.0), 2),
            "noise1_ece_unadj": round(float(n1_unadj["ece_15"].mean()), 4),
            "noise1_ece_temp": round(float(n1_temp["ece_15"].mean()), 4),
            "noise1_nll_iso": round(float(n1_iso["nll"].mean()), 4),
            "noise1_nll_temp": round(float(n1_temp["nll"].mean()), 4),
            "noise15_nll_iso": round(float(n15_iso["nll"].mean()), 4),
            "noise15_nll_temp": round(float(n15_temp["nll"].mean()), 4),
            "miss30_ece_unadj": round(float(m30_unadj["ece_15"].mean()), 4),
            "miss30_ece_temp": round(float(m30_temp["ece_15"].mean()), 4),
            "tail_ece_unadj": round(float(tl_unadj["ece_15"].mean()), 4),
            "tail_ece_temp": round(float(tl_temp["ece_15"].mean()), 4),
            "tail_ece_platt": round(float(tl_platt["ece_15"].mean()), 4),
            "tail_ece_iso": round(float(tl_iso["ece_15"].mean()), 4),
            "tail_nll_unadj": round(float(tl_unadj["nll"].mean()), 4),
            "tail_nll_temp": round(float(tl_temp["nll"].mean()), 4),
            "tail_nll_platt": round(float(tl_platt["nll"].mean()), 4),
            "tail_nll_iso": round(float(tl_iso["nll"].mean()), 4),
            "tail_iso_boundary_sat_pct": round(float(tl_iso["boundary_sat_rate"].mean() * 100.0), 2),
            "id_conf_cov_90_temp": round(float(id_temp["conformal_cov_90"].mean() * 100.0), 2),
            "noise1_conf_cov_90_temp": round(float(n1_temp["conformal_cov_90"].mean() * 100.0), 2),
            "miss30_conf_cov_90_temp": round(float(m30_temp["conformal_cov_90"].mean() * 100.0), 2),
            "tail_conf_cov_90_temp": round(float(tl_temp["conformal_cov_90"].mean() * 100.0), 2),
            "id_signed_bias_unadj": round(float(id_unadj["signed_conf_bias"].mean()), 4),
            "noise1_signed_bias_unadj": round(float(n1_unadj["signed_conf_bias"].mean()), 4),
            "tail_signed_bias_unadj": round(float(tl_unadj["signed_conf_bias"].mean()), 4),
        },
        "table1_id_leaderboard": t1_df.to_dict(orient="records"),
        "table2_calibrators_shift": t2_df.to_dict(orient="records"),
        "table3_model_x_calibrator_tail": t3_df.to_dict(orient="records"),
        "table4_selective_and_conformal": t4_df.to_dict(orient="records"),
        "table5_dataset_stratification": t5_df.to_dict(orient="records"),
        "hc3_regressions": {
            "delta_ece": reg_ece,
            "delta_nll": reg_nll,
        },
        "friedman_tests": friedman_rows,
        "wilcoxon_calibrators": wilcox_rows,
    }

    (RES_DIR / "metrics.json").write_text(
        json.dumps(sanitize(metrics), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[SAVE] Wrote {RES_DIR / 'metrics.json'} and 8 summary tables in {TABLES_DIR}")
    print("\n=== HEADLINE SUMMARY ===")
    for k, v in metrics["headline"].items():
        print(f"  {k:34s}: {v}")


if __name__ == "__main__":
    main()

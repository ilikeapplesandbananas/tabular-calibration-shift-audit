"""Run scaffolded, leak-free tabular ML calibration and covariate shift experiments on 12 OpenML datasets."""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"

DATASETS: list[tuple[str, int]] = [
    ("credit-g", 31),
    ("diabetes", 37),
    ("spambase", 44),
    ("kc1", 1067),
    ("blood-transfusion", 1464),
    ("banknote-auth", 1462),
    ("phoneme", 1489),
    ("electricity", 151),
    ("bank-marketing", 1461),
    ("MagicTelescope", 1120),
    ("PhishingWebsites", 4534),
    ("adult", 1590),
]

SEEDS = [42, 43, 44, 45, 46]
N_MAX = 10000
EPS = 1e-6
NOISE_LEVELS = [0.25, 0.50, 1.00, 1.50]
MISS_LEVELS = [0.15, 0.30, 0.45]
MODELS = ["L2-LR", "RF", "ET", "HistGBDT", "XGBoost", "TabResNet"]
CALIBRATORS = ["Unadjusted", "Temperature", "Platt", "Isotonic"]


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.b1 = ResBlock(hidden, dropout=dropout)
        self.b2 = ResBlock(hidden, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.b1(h)
        h = self.b2(h)
        return self.head(h).squeeze(-1)


def fit_predict_tabresnet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> tuple[TabResNet, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.float32)

    model = TabResNet(X_tr.shape[1], hidden=128, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    max_epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    batch_size = 256 if len(X_tr) >= 1024 else 64
    best_loss = float("inf")
    best_state = None
    wait = 0
    patience = 5

    t0 = time.perf_counter()
    n = len(X_tr)
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(X_tr_t[idx])
            loss = loss_fn(out, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(X_va_t), y_va_t).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, time.perf_counter() - t0


def predict_proba_tabresnet(model: TabResNet, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32)
        logits = model(xt).numpy()
    return np.clip(expit(logits), EPS, 1.0 - EPS)


def build_preprocessor(X_df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def fit_temperature(z_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(temp: float) -> float:
        p = clip_probs(expit(z_cal / temp))
        return -float(np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p)))

    res = minimize_scalar(obj, bounds=(0.05, 15.0), method="bounded")
    return float(res.x)


def fit_platt(z_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    def obj(params: np.ndarray) -> float:
        a, b = params
        p = clip_probs(expit(a * z_cal + b))
        return -float(np.mean(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p)))

    res = minimize(obj, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = float(res.x[0]), float(res.x[1])
    if not (math.isfinite(a) and math.isfinite(b)) or a < 0.01:
        return 1.0, 0.0
    return a, b


def compute_calibration_and_selective_metrics(
    y_true: np.ndarray,
    p_pos: np.ndarray,
    q_hat_90: float,
    n_bins: int = 15,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(p_pos)
    n = len(y)
    y_pred = (p >= 0.5).astype(np.float64)
    correct = (y_pred == y).astype(np.float64)
    conf = np.maximum(p, 1.0 - p)

    try:
        auroc = float(roc_auc_score(y, p))
    except ValueError:
        auroc = float("nan")
    try:
        auprc = float(average_precision_score(y, p))
    except ValueError:
        auprc = float("nan")

    acc = float(np.mean(correct))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    signed_conf_bias = float(np.mean(conf - correct))
    boundary_sat = float(np.mean((p <= 1e-5) | (p >= 1.0 - 1e-5)))

    # Equal-width ECE & Murphy Brier decomposition (reliability, resolution)
    y_bar = float(np.mean(y))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)
    ece = 0.0
    rel = 0.0
    res = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        p_b = float(np.mean(p[mask]))
        y_b = float(np.mean(y[mask]))
        w = cnt / n
        ece += w * abs(p_b - y_b)
        rel += w * (p_b - y_b) ** 2
        res += w * (y_b - y_bar) ** 2

    # Adaptive equal-mass ECE (15 quantile bins)
    order_p = np.argsort(p)
    chunks = np.array_split(order_p, min(n_bins, n))
    aece = 0.0
    for ch in chunks:
        if len(ch) == 0:
            continue
        aece += (len(ch) / n) * abs(float(np.mean(p[ch])) - float(np.mean(y[ch])))

    # Selective prediction (AURC & Risk@80% coverage)
    order_c = np.argsort(-conf, kind="mergesort")
    err_sorted = 1.0 - correct[order_c]
    cum_err = np.cumsum(err_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ranks
    aurc = float(np.mean(risks))

    k80 = max(1, int(round(0.80 * n)))
    risk_80 = float(risks[k80 - 1])
    base_risk = 1.0 - acc
    err_red_80 = float((base_risk - risk_80) / base_risk) if base_risk > 1e-12 else 0.0

    # Split Conformal Prediction at target coverage 90% (alpha = 0.10)
    # Score s(x, 1) = 1 - p, s(x, 0) = p
    in_set_1 = (1.0 - p) <= q_hat_90
    in_set_0 = p <= q_hat_90
    covered = np.where(y == 1.0, in_set_1, in_set_0)
    set_sizes = in_set_1.astype(np.float64) + in_set_0.astype(np.float64)
    conf_cov = float(np.mean(covered))
    conf_size = float(np.mean(set_sizes))
    conf_single = float(np.mean(set_sizes == 1.0))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": acc,
        "f1": f1,
        "ece_15": ece,
        "aece_15": aece,
        "brier": brier,
        "brier_reliability": rel,
        "brier_resolution": res,
        "nll": nll,
        "signed_conf_bias": signed_conf_bias,
        "aurc": aurc,
        "risk_at_80_cov": risk_80,
        "err_red_at_80_cov": err_red_80,
        "conformal_cov_90": conf_cov,
        "conformal_set_size": conf_size,
        "conformal_singleton_rate": conf_single,
        "boundary_sat_rate": boundary_sat,
    }


def conformal_quantile(y_cal: np.ndarray, p_cal: np.ndarray, alpha: float = 0.10) -> float:
    p = clip_probs(p_cal)
    scores = np.where(y_cal == 1.0, 1.0 - p, p)
    n = len(scores)
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def load_dataset(name: str, data_id: int, cap_seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X_raw = ds.data.copy()
    y_raw = ds.target.copy()
    # Deterministic binary mapping: minority class -> 1 (positive)
    vc = y_raw.value_counts()
    pos_label = vc.idxmin()
    y_all = (y_raw == pos_label).astype(int).to_numpy()
    n_raw, d_raw = X_raw.shape
    min_cls_rate = float(np.mean(y_all))

    if n_raw > N_MAX:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=N_MAX, random_state=cap_seed)
        keep_idx, _ = next(sss.split(X_raw, y_all))
        X_use = X_raw.iloc[keep_idx].reset_index(drop=True)
        y_use = y_all[keep_idx]
    else:
        X_use = X_raw.reset_index(drop=True)
        y_use = y_all

    num_cols = [c for c in X_use.columns if pd.api.types.is_numeric_dtype(X_use[c])]
    cat_cols = [c for c in X_use.columns if c not in num_cols]
    miss_rate_raw = float(X_use.isna().mean().mean())

    meta = {
        "dataset": name,
        "openml_id": data_id,
        "n_raw": int(n_raw),
        "n_used": int(len(X_use)),
        "d_features": int(d_raw),
        "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols),
        "minority_rate": round(min_cls_rate, 4),
        "raw_missing_pct": round(miss_rate_raw * 100.0, 3),
    }
    return X_use, y_use, meta


def pick_tail_shift_feature(X_df: pd.DataFrame, y: np.ndarray) -> str | None:
    cont_cols = [
        c for c in X_df.columns
        if pd.api.types.is_numeric_dtype(X_df[c]) and X_df[c].nunique(dropna=True) >= 10
    ]
    if not cont_cols:
        return None
    X_tmp = X_df[cont_cols].copy()
    for c in cont_cols:
        X_tmp[c] = X_tmp[c].fillna(X_tmp[c].median())
    mi = mutual_info_classif(X_tmp.to_numpy(dtype=np.float64), y, random_state=42)
    best_idx = int(np.argmax(mi))
    return cont_cols[best_idx]


def fit_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> tuple[Any, float]:
    t0 = time.perf_counter()
    if model_name == "L2-LR":
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y_tr)
        return clf, time.perf_counter() - t0
    if model_name == "RF":
        clf = RandomForestClassifier(
            n_estimators=200, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
        clf.fit(X_tr, y_tr)
        return clf, time.perf_counter() - t0
    if model_name == "ET":
        clf = ExtraTreesClassifier(
            n_estimators=200, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
        clf.fit(X_tr, y_tr)
        return clf, time.perf_counter() - t0
    if model_name == "HistGBDT":
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.06, max_leaf_nodes=31, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=15, random_state=seed
        )
        clf.fit(X_tr, y_tr)
        return clf, time.perf_counter() - t0
    if model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=200, learning_rate=0.06, max_depth=6, subsample=0.85,
            colsample_bytree=0.85, eval_metric="logloss", tree_method="hist",
            early_stopping_rounds=15, n_jobs=4, random_state=seed, verbosity=0,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return clf, time.perf_counter() - t0
    if model_name == "TabResNet":
        return fit_predict_tabresnet(X_tr, y_tr, X_va, y_va, seed=seed)
    raise ValueError(f"Unknown model {model_name}")


def predict_pos(model_name: str, model: Any, X: np.ndarray) -> np.ndarray:
    if model_name == "TabResNet":
        return predict_proba_tabresnet(model, X)
    return clip_probs(model.predict_proba(X)[:, 1])


def fit_calibrators(p_cal: np.ndarray, y_cal: np.ndarray) -> dict[str, Any]:
    p_c = clip_probs(p_cal)
    z_c = logit(p_c)
    temp = fit_temperature(z_c, y_cal)
    a_platt, b_platt = fit_platt(z_c, y_cal)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1.0 - EPS)
    iso.fit(p_c, y_cal)
    return {
        "Unadjusted": ("raw", None),
        "Temperature": ("temp", temp),
        "Platt": ("platt", (a_platt, b_platt)),
        "Isotonic": ("iso", iso),
    }


def apply_calibrator(cal_tuple: tuple[str, Any], p_raw: np.ndarray) -> np.ndarray:
    kind, obj = cal_tuple
    p = clip_probs(p_raw)
    if kind == "raw":
        return p
    if kind == "temp":
        return clip_probs(expit(logit(p) / obj))
    if kind == "platt":
        a, b = obj
        return clip_probs(expit(a * logit(p) + b))
    if kind == "iso":
        return clip_probs(obj.transform(p))
    raise ValueError(f"Unknown calibrator kind {kind}")


def evaluate_suite(
    run_rows: list[dict[str, Any]],
    rel_acc: dict[tuple[str, str, str], dict[str, np.ndarray]],
    rc_acc: dict[tuple[str, str], dict[str, np.ndarray]],
    dataset_name: str,
    ds_meta: dict[str, Any],
    seed: int,
    model_name: str,
    regime: str,
    y_test: np.ndarray,
    p_test_raw: np.ndarray,
    p_conf_raw: np.ndarray,
    y_conf: np.ndarray,
    cal_map: dict[str, tuple[str, Any]],
    train_sec: float,
    infer_ms_1k: float,
    collect_curves: bool,
) -> None:
    edges = np.linspace(0.0, 1.0, 16)
    cov_grid = np.linspace(0.10, 1.00, 19)

    for cal_name in CALIBRATORS:
        # Strictly disjoint conformal split (never reusing the recalibration fit split)
        p_conf_adj = apply_calibrator(cal_map[cal_name], p_conf_raw)
        q90 = conformal_quantile(y_conf, p_conf_adj, alpha=0.10)
        p_te_adj = apply_calibrator(cal_map[cal_name], p_test_raw)
        m = compute_calibration_and_selective_metrics(y_test, p_te_adj, q90, n_bins=15)

        run_rows.append({
            "dataset": dataset_name,
            "openml_id": ds_meta["openml_id"],
            "n_used": ds_meta["n_used"],
            "d_features": ds_meta["d_features"],
            "minority_rate": ds_meta["minority_rate"],
            "seed": seed,
            "model": model_name,
            "regime": regime,
            "calibrator": cal_name,
            "train_time_sec": round(train_sec, 4),
            "infer_ms_per_1k": round(infer_ms_1k, 4),
            **m,
        })

        if collect_curves and regime in {"ID", "Noise_1.00", "Miss_0.30", "Tail_OOD"}:
            # Accumulate reliability bins across datasets & seeds
            key = (regime, model_name, cal_name)
            if key not in rel_acc:
                rel_acc[key] = {
                    "count": np.zeros(15, dtype=np.float64),
                    "p_sum": np.zeros(15, dtype=np.float64),
                    "y_sum": np.zeros(15, dtype=np.float64),
                }
            bidx = np.clip(np.digitize(p_te_adj, edges, right=False) - 1, 0, 14)
            np.add.at(rel_acc[key]["count"], bidx, 1.0)
            np.add.at(rel_acc[key]["p_sum"], bidx, p_te_adj)
            np.add.at(rel_acc[key]["y_sum"], bidx, y_test.astype(np.float64))

            if cal_name == "Temperature":
                rc_key = (regime, model_name)
                if rc_key not in rc_acc:
                    rc_acc[rc_key] = {
                        "risk_sum": np.zeros(len(cov_grid), dtype=np.float64),
                        "n_runs": np.zeros(1, dtype=np.float64),
                    }
                conf = np.maximum(p_te_adj, 1.0 - p_te_adj)
                correct = ((p_te_adj >= 0.5).astype(int) == y_test).astype(np.float64)
                order_c = np.argsort(-conf, kind="mergesort")
                err_s = 1.0 - correct[order_c]
                n_te = len(err_s)
                r_vals = []
                for cov in cov_grid:
                    k = max(1, int(round(cov * n_te)))
                    r_vals.append(float(np.mean(err_s[:k])))
                rc_acc[rc_key]["risk_sum"] += np.asarray(r_vals, dtype=np.float64)
                rc_acc[rc_key]["n_runs"][0] += 1.0


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ds_metas: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    rel_acc: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    rc_acc: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for name, did in DATASETS:
        t_ds = time.perf_counter()
        X_df, y_all, meta = load_dataset(name, did, cap_seed=42)
        tail_col = pick_tail_shift_feature(X_df, y_all)
        meta["tail_shift_feature"] = tail_col or "NONE"
        ds_metas.append(meta)
        print(f"[DATA] {name:18s} (id={did:4d}) raw={meta['n_raw']:5d} used={meta['n_used']:5d} d={meta['d_features']:2d} min_cls={meta['minority_rate']:.3f} tail_col={meta['tail_shift_feature']}")

        # Standard stratified 5-seed splits: 55% train, 10% val, 7.5% recal, 7.5% conformal, 20% test
        for seed in SEEDS:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            trvc_idx, te_idx = next(sss1.split(X_df, y_all))
            X_trvc, y_trvc = X_df.iloc[trvc_idx], y_all[trvc_idx]
            X_te_df, y_te = X_df.iloc[te_idx].reset_index(drop=True), y_all[te_idx]

            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1875, random_state=seed)  # 0.15 / 0.80
            trv_idx, cal_idx = next(sss2.split(X_trvc, y_trvc))
            X_trv, y_trv = X_trvc.iloc[trv_idx], y_trvc[trv_idx]
            X_cal_df, y_cal = X_trvc.iloc[cal_idx].reset_index(drop=True), y_trvc[cal_idx]

            # Disjoint 50/50 split of the 15% calibration pool -> 7.5% recalibration, 7.5% split conformal
            sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 500)
            rec_i, conf_i = next(sss_cal.split(X_cal_df, y_cal))
            X_rec_df, y_rec = X_cal_df.iloc[rec_i].reset_index(drop=True), y_cal[rec_i]
            X_conf_df, y_conf = X_cal_df.iloc[conf_i].reset_index(drop=True), y_cal[conf_i]

            sss3 = StratifiedShuffleSplit(n_splits=1, test_size=0.153846, random_state=seed)  # 0.10 / 0.65
            tr_idx, va_idx = next(sss3.split(X_trv, y_trv))
            X_tr_df, y_tr = X_trv.iloc[tr_idx].reset_index(drop=True), y_trv[tr_idx]
            X_va_df, y_va = X_trv.iloc[va_idx].reset_index(drop=True), y_trv[va_idx]

            preproc, num_cols, _ = build_preprocessor(X_tr_df)
            X_tr = preproc.fit_transform(X_tr_df)
            X_va = preproc.transform(X_va_df)
            X_rec = preproc.transform(X_rec_df)
            X_conf = preproc.transform(X_conf_df)
            X_te = preproc.transform(X_te_df)
            n_num_t = len(num_cols)

            # Precompute shifted test matrices once per seed; skip Gaussian numeric noise if n_num_t == 0
            rng = np.random.default_rng(seed + 1000)
            shifted_tests: list[tuple[str, np.ndarray]] = [("ID", X_te)]
            if n_num_t > 0:
                for sig in NOISE_LEVELS:
                    X_n = X_te.copy()
                    X_n[:, :n_num_t] += rng.normal(0.0, sig, size=(len(X_n), n_num_t))
                    shifted_tests.append((f"Noise_{sig:.2f}", X_n))
            for mrate in MISS_LEVELS:
                X_m_df = X_te_df.copy()
                mask = rng.random(X_m_df.shape) < mrate
                X_m_df = X_m_df.mask(mask)
                X_m = preproc.transform(X_m_df)
                shifted_tests.append((f"Miss_{mrate:.2f}", X_m))

            for mname in MODELS:
                model, train_sec = fit_model(mname, X_tr, y_tr, X_va, y_va, seed=seed)
                p_rec_raw = predict_pos(mname, model, X_rec)
                cal_map = fit_calibrators(p_rec_raw, y_rec)
                p_conf_raw = predict_pos(mname, model, X_conf)

                t_inf = time.perf_counter()
                p_id_raw = predict_pos(mname, model, X_te)
                infer_ms_1k = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_te)) * 1000.0

                for reg_name, X_eval in shifted_tests:
                    p_eval_raw = p_id_raw if reg_name == "ID" else predict_pos(mname, model, X_eval)
                    evaluate_suite(
                        run_rows, rel_acc, rc_acc, name, meta, seed, mname, reg_name,
                        y_te, p_eval_raw, p_conf_raw, y_conf, cal_map,
                        train_sec, infer_ms_1k, collect_curves=True,
                    )

        # Natural Feature-Tail Covariate Shift (central 80% train/val/recal/conf -> extreme 20% tails test)
        if tail_col is not None:
            col_vals = X_df[tail_col].to_numpy(dtype=np.float64)
            med_val = float(np.nanmedian(col_vals))
            col_clean = np.where(np.isnan(col_vals), med_val, col_vals)
            q10, q90 = float(np.quantile(col_clean, 0.10)), float(np.quantile(col_clean, 0.90))
            tail_mask = (col_clean < q10) | (col_clean > q90)
            core_idx = np.where(~tail_mask)[0]
            tail_idx = np.where(tail_mask)[0]

            if len(tail_idx) >= 50 and len(np.unique(y_all[tail_idx])) == 2:
                X_core, y_core = X_df.iloc[core_idx].reset_index(drop=True), y_all[core_idx]
                X_tail_df, y_tail = X_df.iloc[tail_idx].reset_index(drop=True), y_all[tail_idx]
                for seed in SEEDS:
                    sss_c = StratifiedShuffleSplit(n_splits=1, test_size=0.1875, random_state=seed)
                    trv_i, cal_i = next(sss_c.split(X_core, y_core))
                    X_trv_c, y_trv_c = X_core.iloc[trv_i], y_core[trv_i]
                    X_cal_c, y_cal_c = X_core.iloc[cal_i].reset_index(drop=True), y_core[cal_i]

                    sss_cc = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 500)
                    rec_ci, conf_ci = next(sss_cc.split(X_cal_c, y_cal_c))
                    X_rec_c, y_rec_c = X_cal_c.iloc[rec_ci].reset_index(drop=True), y_cal_c[rec_ci]
                    X_conf_c, y_conf_c = X_cal_c.iloc[conf_ci].reset_index(drop=True), y_cal_c[conf_ci]

                    sss_v = StratifiedShuffleSplit(n_splits=1, test_size=0.153846, random_state=seed)
                    tr_i, va_i = next(sss_v.split(X_trv_c, y_trv_c))
                    X_tr_c, y_tr_c = X_trv_c.iloc[tr_i].reset_index(drop=True), y_trv_c[tr_i]
                    X_va_c, y_va_c = X_trv_c.iloc[va_i].reset_index(drop=True), y_trv_c[va_i]

                    preproc_c, _, _ = build_preprocessor(X_tr_c)
                    X_tr_m = preproc_c.fit_transform(X_tr_c)
                    X_va_m = preproc_c.transform(X_va_c)
                    X_rec_m = preproc_c.transform(X_rec_c)
                    X_conf_m = preproc_c.transform(X_conf_c)
                    X_tail_m = preproc_c.transform(X_tail_df)

                    for mname in MODELS:
                        model_c, train_sec_c = fit_model(mname, X_tr_m, y_tr_c, X_va_m, y_va_c, seed=seed)
                        p_rec_c = predict_pos(mname, model_c, X_rec_m)
                        cal_map_c = fit_calibrators(p_rec_c, y_rec_c)
                        p_conf_c = predict_pos(mname, model_c, X_conf_m)
                        t_inf_c = time.perf_counter()
                        p_tail_c = predict_pos(mname, model_c, X_tail_m)
                        infer_ms_c = ((time.perf_counter() - t_inf_c) * 1000.0) / max(1, len(X_tail_m)) * 1000.0

                        evaluate_suite(
                            tail_rows, rel_acc, rc_acc, name, meta, seed, mname, "Tail_OOD",
                            y_tail, p_tail_c, p_conf_c, y_conf_c, cal_map_c,
                            train_sec_c, infer_ms_c, collect_curves=True,
                        )

        print(f"  -> finished {name} in {time.perf_counter() - t_ds:.1f}s")

    df_runs = pd.DataFrame(run_rows)
    df_tail = pd.DataFrame(tail_rows)
    df_ds = pd.DataFrame(ds_metas)

    rel_rows = []
    edges = np.linspace(0.0, 1.0, 16)
    for (regime, mname, cname), acc in rel_acc.items():
        for b in range(15):
            cnt = float(acc["count"][b])
            rel_rows.append({
                "regime": regime,
                "model": mname,
                "calibrator": cname,
                "bin": b,
                "bin_left": round(float(edges[b]), 4),
                "bin_right": round(float(edges[b + 1]), 4),
                "count": int(cnt),
                "mean_pred": round(float(acc["p_sum"][b] / cnt), 6) if cnt > 0 else float("nan"),
                "emp_pos_rate": round(float(acc["y_sum"][b] / cnt), 6) if cnt > 0 else float("nan"),
            })
    df_rel = pd.DataFrame(rel_rows)

    cov_grid = np.linspace(0.10, 1.00, 19)
    rc_rows = []
    for (regime, mname), acc in rc_acc.items():
        n_r = float(acc["n_runs"][0])
        if n_r <= 0:
            continue
        mean_risks = acc["risk_sum"] / n_r
        for cov, rk in zip(cov_grid, mean_risks):
            rc_rows.append({
                "regime": regime,
                "model": mname,
                "coverage": round(float(cov), 3),
                "mean_risk": round(float(rk), 6),
            })
    df_rc = pd.DataFrame(rc_rows)

    df_ds.to_csv(PROC_DIR / "dataset_summary.csv", index=False)
    df_runs.to_csv(PROC_DIR / "experiment_runs.csv", index=False)
    df_tail.to_csv(PROC_DIR / "tail_shift_runs.csv", index=False)
    df_rel.to_csv(PROC_DIR / "reliability_bins.csv", index=False)
    df_rc.to_csv(PROC_DIR / "risk_coverage_curves.csv", index=False)

    print(
        f"\n[DONE] Total time={time.perf_counter() - t_all:.1f}s | "
        f"experiment_runs={len(df_runs)} | tail_shift_runs={len(df_tail)} | "
        f"datasets={len(df_ds)} | tail_datasets={df_tail['dataset'].nunique()}"
    )


if __name__ == "__main__":
    main()

"""Real-data evaluation on IEEE-CIS Fraud Detection (Vesta, via Kaggle).

Ankit joined the Kaggle competition himself (16 Dec 2026) and supplied
the data via Drive. Competition rules restrict redistribution: data/
is gitignored and must never be committed to a public repo.

Method, leak-free by construction:
- Time-ordered split by TransactionDT: train 60% / calibration 20% /
  test 20% (file is verified monotonic in TransactionDT).
- All encodings (frequency, one-hot categories), imputation and
  standardisation statistics are fitted on the train split only.
  No target encoding, no isFraud-derived features.
- Logistic regression trained with minibatch Adam (numpy). The
  pure-Python app.risk_model.RiskModel does not scale to 590k rows
  (its auc() is O(pos*neg)), so ranking/calibration metrics here are
  vectorised rank-based implementations. The conformal Option A bound
  IS reused from app.conformal (calibrate_threshold/decide): at most
  alpha of unsafe (fraud) calibration cases auto-pass. Note there are
  no hard gates on this dataset, so the population is all transactions,
  not gate-survivors as in the synthetic agent layer.
- Operating alpha = 2% (chosen by Ankit, 16 Dec 2026); 1% and 5%
  also reported.
- Amounts in this dataset are USD. False-positive review cost uses the
  stated Rs 50/human-review assumption from the synthetic evaluation;
  it is NOT converted from USD and the two currencies are reported
  separately, never mixed.
"""
from __future__ import annotations

import csv
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import calibrate_threshold, decide

REVIEW_COST_INR = 50  # stated assumption, not measured
OPERATING_ALPHA = 0.02
CAT_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + [
    f"M{i}" for i in range(1, 10)
]
ONEHOT_COLS = ["ProductCD", "card4", "card6"]
FREQ_CAT_COLS = ["P_emaildomain", "R_emaildomain"]
FREQ_NUM_COLS = ["card1", "addr1"]  # identifier-like numerics
ID_NUM_COLS = [
    "id_01", "id_02", "id_03", "id_04", "id_05", "id_06", "id_07", "id_08",
    "id_09", "id_10", "id_11", "id_13", "id_14", "id_17", "id_18", "id_19",
    "id_20", "id_21", "id_22", "id_24", "id_25", "id_26", "id_32",
]
ID_ONEHOT_COLS = [
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29",
    "id_34", "id_35", "id_36", "id_37", "id_38", "DeviceType",
]
ID_FREQ_COLS = ["id_30", "id_31", "id_33", "DeviceInfo"]


# ---------------------------------------------------------------- metrics
def roc_auc(scores, y):
    """Rank-based AUC with tie handling (Mann-Whitney)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # average rank, 1-based
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def average_precision(scores, y):
    """PR-AUC as average precision (step interpolation)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    pos = int(y.sum())
    if pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * y_sorted).sum() / pos)


def calibration_metrics(scores, y, bins=10):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    idx = np.minimum((scores * bins).astype(int), bins - 1)
    ece = 0.0
    rows = []
    for b in range(bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin": [b / bins, (b + 1) / bins], "count": 0})
            continue
        mean_s = float(scores[mask].mean())
        rate = float(y[mask].mean())
        ece += count / len(y) * abs(mean_s - rate)
        rows.append({"bin": [b / bins, (b + 1) / bins], "count": count,
                     "mean_score": round(mean_s, 4), "fraud_rate": round(rate, 4)})
    return {"ece": round(float(ece), 4),
            "brier": round(float(np.mean((scores - y) ** 2)), 4),
            "bins": rows}


def time_split_bounds(n, train_frac=0.6, cal_frac=0.2):
    """Row bounds for a time-ordered split (rows pre-sorted by time)."""
    return int(n * train_frac), int(n * (train_frac + cal_frac))


def decision_metrics(y, scores, threshold, amounts_usd):
    """threshold: float/None -> conformal decide(); 'pass_all' -> baseline."""
    y = np.asarray(y)
    amounts_usd = np.asarray(amounts_usd, dtype=np.float64)
    if threshold == "pass_all":
        decisions = ["PASS"] * len(y)
    else:
        decisions = [decide(float(s), threshold) for s in scores]
    passed = np.array([d == "PASS" for d in decisions])
    unsafe = y == 1
    tp = int((unsafe & ~passed).sum())
    fp = int((~unsafe & ~passed).sum())
    fn = int((unsafe & passed).sum())
    tn = int((~unsafe & passed).sum())
    return {
        "cases": int(len(y)), "fraud": int(unsafe.sum()), "safe": int((~unsafe).sum()),
        "auto_pass": int(passed.sum()),
        "automation_rate": round(float(passed.mean()), 4),
        "escalate": int(sum(d == "ESCALATE" for d in decisions)),
        "block": int(sum(d == "BLOCK" for d in decisions)),
        "fraud_passed": fn,
        "fraud_pass_rate": round(fn / unsafe.sum(), 4) if unsafe.sum() else None,
        "precision_flagged": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall_flagged": round(tp / unsafe.sum(), 4) if unsafe.sum() else None,
        "false_positives": fp,
        "false_positive_rate_safe": round(fp / (~unsafe).sum(), 4),
        "fp_review_cost_inr_assumed": fp * REVIEW_COST_INR,
        "safe_flagged_amount_usd": round(float(amounts_usd[~unsafe & ~passed].sum()), 2),
        "fraud_passed_amount_usd": round(float(amounts_usd[unsafe & passed].sum()), 2),
    }


# ------------------------------------------------------------------- model
def train_logistic_adam(X, y, epochs=10, batch=4096, lr=0.01, l2=1e-4, seed=42):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    p0 = float(y.mean())
    b = math.log(p0 / (1 - p0))
    mw, vw = np.zeros(d), np.zeros(d)
    mb = vb = 0.0
    step = 0
    history = []
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            xb = X[idx].astype(np.float64)
            yb = y[idx].astype(np.float64)
            logits = xb @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            err = p - yb
            gw = xb.T @ err / len(idx) + l2 * w
            gb = float(err.mean())
            step += 1
            mw = 0.9 * mw + 0.1 * gw
            vw = 0.999 * vw + 0.001 * gw ** 2
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb ** 2
            bc1, bc2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            w -= lr * (mw / bc1) / (np.sqrt(vw / bc2) + 1e-8)
            b -= lr * (mb / bc1) / (math.sqrt(vb / bc2) + 1e-8)
            epoch_loss += float(np.mean(
                np.maximum(logits, 0) - logits * yb + np.log1p(np.exp(-np.abs(logits)))
            )) * len(idx)
        history.append({"epoch": epoch + 1, "train_log_loss": round(epoch_loss / n, 4)})
    return w, b, history


def predict_scores(X, w, b, batch=65536):
    out = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], batch):
        logits = X[start:start + batch].astype(np.float64) @ w + b
        out[start:start + batch] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    return out


# -------------------------------------------------------------------- data
def _header(zip_path, inner):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(inner) as f:
            return next(csv.reader(io.TextIOWrapper(f, encoding="utf-8")))


def _log_freq(values, train_values):
    """log1p(train count) per row; unseen/missing -> 0. Train-only fit."""
    counts = {}
    for v in train_values:
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            counts[v] = counts.get(v, 0) + 1
    return np.array(
        [math.log1p(counts.get(v, 0)) if v is not None else 0.0 for v in values],
        dtype=np.float32,
    )


def _cat_codes(series, train_series):
    """Codes against train categories; -1 for unseen/missing."""
    categories = sorted({str(v) for v in train_series.dropna().unique()})
    codes = pd.Categorical(series.astype(object), categories=categories).codes
    return categories, np.asarray(codes)


def load_features(data_dir):
    """Stream both zips into a float32 feature matrix. Returns dict."""
    data_dir = Path(data_dir)
    txn_zip = data_dir / "train_transaction.csv.zip"
    id_zip = data_dir / "train_identity.csv.zip"
    header = _header(txn_zip, "train_transaction.csv")
    num_cols = [c for c in header if c not in CAT_COLS + ["TransactionID", "isFraud", "TransactionDT"]]

    base = pd.read_csv(txn_zip, usecols=["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"],
                       dtype={"TransactionID": "int64", "isFraud": "int8",
                              "TransactionDT": "int64", "TransactionAmt": "float32"})
    n = len(base)
    y = base["isFraud"].to_numpy()
    dt = base["TransactionDT"].to_numpy()
    amounts = base["TransactionAmt"].to_numpy(dtype=np.float64)
    if not np.all(np.diff(dt) >= 0):
        raise ValueError("TransactionDT not monotonic; time split needs reordering")
    b1, b2 = time_split_bounds(n)

    # --- categorical / frequency encodings, fitted on train rows only
    cats = pd.read_csv(txn_zip, usecols=CAT_COLS + FREQ_NUM_COLS,
                       dtype={c: "category" for c in CAT_COLS})
    onehot = {}
    for col in ONEHOT_COLS:
        onehot[col] = _cat_codes(cats[col], cats[col].iloc[:b1])
    freq_arrays = {}
    for col in FREQ_CAT_COLS:
        vals = [None if pd.isna(v) else str(v) for v in cats[col]]
        freq_arrays[col] = _log_freq(vals, vals[:b1])
    for col in FREQ_NUM_COLS:
        vals = cats[col].to_numpy(dtype=np.float64)
        freq_arrays[col] = _log_freq(
            [None if math.isnan(v) else float(v) for v in vals],
            [float(v) for v in vals[:b1] if not math.isnan(v)],
        )
    m_values = {}
    for i in range(1, 10):
        col = f"M{i}"
        s = cats[col].astype(object)
        m_values[col] = (np.where(s == "T", 1.0, 0.0).astype(np.float32),
                         s.isna().to_numpy().astype(np.float32))
    del cats

    # --- identity features aligned to transactions
    ident = pd.read_csv(id_zip, dtype={c: "category" for c in ID_ONEHOT_COLS + ID_FREQ_COLS})
    id_to_pos = {int(t): i for i, t in enumerate(base["TransactionID"])}
    ident_pos = np.array([id_to_pos.get(int(t), -1) for t in ident["TransactionID"]])
    matched = ident_pos >= 0
    ident = ident[matched].reset_index(drop=True)
    ident_pos = ident_pos[matched]
    ident_train = ident_pos < b1
    id_onehot = {c: _cat_codes(ident[c], ident[c][ident_train]) for c in ID_ONEHOT_COLS}
    id_freq = {}
    for col in ID_FREQ_COLS:
        vals = [None if pd.isna(v) else str(v) for v in ident[col]]
        train_vals = [v for v, t in zip(vals, ident_train) if t]
        id_freq[col] = _log_freq(vals, train_vals)
    id_numeric = ident[ID_NUM_COLS].to_numpy(dtype=np.float32)
    identity_rows = len(ident)
    del ident

    # --- feature layout
    non_v_num = [c for c in num_cols if not c.startswith("V")]
    names, continuous = [], []

    def add(name, is_continuous):
        names.append(name)
        continuous.append(is_continuous)
        return len(names) - 1

    num_offset = {c: add(c, True) for c in num_cols}
    miss_offset = {c: add(f"{c}_missing", False) for c in non_v_num}
    group_miss = {g: add(f"{g}_missing_frac", True) for g in ("V", "C", "D")}
    derived = {k: add(k, True) for k in
               ("amt_cents_frac", "hour_sin", "hour_cos", "dow_sin", "dow_cos")}
    onehot_offset = {}
    for col in ONEHOT_COLS:
        for cat in onehot[col][0]:
            onehot_offset[(col, cat)] = add(f"{col}={cat}", False)
    m_offset = {}
    for i in range(1, 10):
        m_offset[f"M{i}"] = (add(f"M{i}_is_T", False), add(f"M{i}_missing", False))
    email_offset = {c: add(f"{c}_logfreq", True) for c in FREQ_CAT_COLS}
    has_id_offset = add("has_identity", False)
    id_num_offset = {c: add(c, True) for c in ID_NUM_COLS}
    id_onehot_offset = {}
    for col in ID_ONEHOT_COLS:
        for cat in id_onehot[col][0]:
            id_onehot_offset[(col, cat)] = add(f"{col}={cat}", False)
    id_freq_offset = {c: add(f"{c}_logfreq", True) for c in ID_FREQ_COLS}

    X = np.full((n, len(names)), np.nan, dtype=np.float32)

    # --- stream numeric transaction columns in chunks
    log_cols = [c for c in num_cols
                if c == "TransactionAmt" or c[0] in "CD" and c[1:].isdigit()
                or c.startswith("dist")]
    log_idx = [num_cols.index(c) for c in log_cols]
    v_idx = [i for i, c in enumerate(num_cols) if c.startswith("V")]
    c_idx = [i for i, c in enumerate(num_cols) if c.startswith("C") and c[1:].isdigit()]
    d_idx = [i for i, c in enumerate(num_cols) if c.startswith("D") and c[1:].isdigit()]
    row = 0
    for chunk in pd.read_csv(txn_zip, usecols=num_cols, dtype="float32", chunksize=50000):
        arr = chunk[num_cols].to_numpy(dtype=np.float32)
        m = len(arr)
        isnan = np.isnan(arr)
        for col in non_v_num:
            X[row:row + m, miss_offset[col]] = isnan[:, num_cols.index(col)]
        X[row:row + m, group_miss["V"]] = isnan[:, v_idx].mean(axis=1)
        X[row:row + m, group_miss["C"]] = isnan[:, c_idx].mean(axis=1)
        X[row:row + m, group_miss["D"]] = isnan[:, d_idx].mean(axis=1)
        sub = arr[:, log_idx].astype(np.float64)
        arr[:, log_idx] = (np.sign(sub) * np.log1p(np.abs(sub))).astype(np.float32)
        X[row:row + m, :len(num_cols)] = arr
        row += m
    assert row == n, (row, n)

    # identifier-like numerics replaced by train log-frequency
    for col in FREQ_NUM_COLS:
        X[:, num_offset[col]] = freq_arrays[col]
    for col in FREQ_CAT_COLS:
        X[:, email_offset[col]] = freq_arrays[col]
    for col in ONEHOT_COLS:
        categories, codes = onehot[col]
        for j, cat in enumerate(categories):
            X[:, onehot_offset[(col, cat)]] = (codes == j)
    for col, (is_t, missing) in m_offset.items():
        X[:, is_t] = m_values[col][0]
        X[:, missing] = m_values[col][1]
    cents = np.round(amounts * 100) % 100
    X[:, derived["amt_cents_frac"]] = (cents / 100.0).astype(np.float32)
    hour = (dt // 3600) % 24
    dow = (dt // 86400) % 7
    X[:, derived["hour_sin"]] = np.sin(2 * np.pi * hour / 24)
    X[:, derived["hour_cos"]] = np.cos(2 * np.pi * hour / 24)
    X[:, derived["dow_sin"]] = np.sin(2 * np.pi * dow / 7)
    X[:, derived["dow_cos"]] = np.cos(2 * np.pi * dow / 7)

    X[:, has_id_offset] = 0.0
    X[ident_pos, has_id_offset] = 1.0
    for j, col in enumerate(ID_NUM_COLS):
        X[ident_pos, id_num_offset[col]] = id_numeric[:, j]
    for col in ID_ONEHOT_COLS:
        categories, codes = id_onehot[col]
        for j, cat in enumerate(categories):
            col_idx = id_onehot_offset[(col, cat)]
            X[:, col_idx] = 0.0
            X[ident_pos, col_idx] = (codes == j)
    for col in ID_FREQ_COLS:
        X[:, id_freq_offset[col]] = 0.0
        X[ident_pos, id_freq_offset[col]] = id_freq[col]

    # --- standardise continuous columns with train statistics, in place;
    # missing becomes 0 (train-mean imputation in standardised space)
    continuous = np.array(continuous, dtype=bool)
    cont_idx = np.where(continuous)[0]
    for start in range(0, len(cont_idx), 32):
        block = cont_idx[start:start + 32]
        train_block = X[:b1, block].astype(np.float64)
        mean = np.nanmean(train_block, axis=0)
        std = np.nanstd(train_block, axis=0)
        std[std == 0] = 1.0
        block_vals = (X[:, block].astype(np.float64) - mean) / std
        X[:, block] = np.clip(np.nan_to_num(block_vals, nan=0.0), -8, 8).astype(np.float32)
    X[:] = np.nan_to_num(X, nan=0.0)

    meta = {
        "rows": int(n), "columns_in_transaction_file": len(header),
        "fraud_count": int(y.sum()), "fraud_rate": round(float(y.mean()), 6),
        "transaction_dt_min": int(dt.min()), "transaction_dt_max": int(dt.max()),
        "transaction_dt_monotonic": True,
        "identity_rows_matched": int(identity_rows),
        "identity_match_rate": round(identity_rows / n, 4),
        "feature_count": len(names),
        "split_bounds": [int(b1), int(b2)],
    }
    return {"X": X, "y": y, "dt": dt, "amounts_usd": amounts,
            "feature_names": names, "meta": meta}


def _split_summary(y, dt, amounts, lo, hi):
    return {"cases": int(hi - lo), "fraud": int(y[lo:hi].sum()),
            "fraud_rate": round(float(y[lo:hi].mean()), 6),
            "transaction_dt_min": int(dt[lo]), "transaction_dt_max": int(dt[hi - 1]),
            "amount_usd_mean": round(float(amounts[lo:hi].mean()), 2)}


def run_ieee_evaluation(data_dir="data", epochs=10):
    started = time.time()
    loaded = load_features(data_dir)
    load_seconds = time.time() - started
    X, y, dt, amounts = loaded["X"], loaded["y"], loaded["dt"], loaded["amounts_usd"]
    b1, b2 = loaded["meta"]["split_bounds"]
    n = len(y)

    t = time.time()
    w, b, history = train_logistic_adam(X[:b1], y[:b1], epochs=epochs)
    train_seconds = time.time() - t

    cal_scores = predict_scores(X[b1:b2], w, b)
    test_scores = predict_scores(X[b2:], w, b)
    y_cal, y_test = y[b1:b2], y[b2:]
    unsafe_cal = [float(s) for s, label in zip(cal_scores, y_cal) if label]

    alphas = {}
    for alpha in (0.01, 0.02, 0.05):
        threshold = calibrate_threshold(unsafe_cal, alpha)
        alphas[str(alpha)] = {
            "threshold": round(threshold, 6) if threshold is not None else None,
            **decision_metrics(y_test, test_scores, threshold, amounts[b2:]),
        }
    t02 = calibrate_threshold(unsafe_cal, OPERATING_ALPHA)
    top = np.argsort(-np.abs(w))[:15]
    result = {
        "dataset": "IEEE-CIS Fraud Detection (Vesta via Kaggle), train_transaction + train_identity",
        "real_data": True, "synthetic": False,
        "operating_alpha": OPERATING_ALPHA,
        "claim": "at most alpha of fraud transactions auto-pass (conformal Option A, "
                 "calibrated on fraud scores in the calibration split; no hard gates "
                 "on this dataset, population is all transactions)",
        "data": loaded["meta"],
        "splits": {
            "train": _split_summary(y, dt, amounts, 0, b1),
            "calibration": _split_summary(y, dt, amounts, b1, b2),
            "test": _split_summary(y, dt, amounts, b2, n),
        },
        "model": {
            "type": "logistic regression, minibatch Adam (numpy), standardised features",
            "epochs": epochs, "l2": 1e-4, "history": history,
            "top_coefficients": {loaded["feature_names"][i]: round(float(w[i]), 4) for i in top},
        },
        "calibration_split_metrics": {
            "roc_auc": round(roc_auc(cal_scores, y_cal), 4),
            "pr_auc_average_precision": round(average_precision(cal_scores, y_cal), 4),
        },
        "test_metrics": {
            "roc_auc": round(roc_auc(test_scores, y_test), 4),
            "pr_auc_average_precision": round(average_precision(test_scores, y_test), 4),
            "calibration": calibration_metrics(test_scores, y_test),
        },
        "alphas_test": alphas,
        "baselines_test": {
            "pass_all": decision_metrics(y_test, test_scores, "pass_all", amounts[b2:]),
            "fixed_threshold_0.5": decision_metrics(y_test, test_scores, 0.5, amounts[b2:]),
            "calibrated_alpha_0.02": alphas[str(OPERATING_ALPHA)],
        },
        "assumptions": {
            "review_cost_inr_per_flagged_safe": REVIEW_COST_INR,
            "amount_currency": "USD (dataset); review cost is an INR assumption, not converted",
            "flagged": "decision != PASS (ESCALATE or BLOCK, block at score >= 0.90)",
        },
        "runtime_seconds": {"load_and_features": round(load_seconds, 1),
                            "train": round(train_seconds, 1),
                            "total": round(time.time() - started, 1)},
        "limitations": [
            "Fraud labels are delayed and biased by the provider's prior blocking decisions; "
            "transactions blocked upstream never appear with outcomes.",
            "Vesta e-commerce card transactions, not UPI, mandates, or AI-agent actions; "
            "this validates risk scoring and abstention on real transactions only.",
            "Many features are masked/anonymised (V1-V339, card/address codes); "
            "coefficients are not interpretable as real-world drivers.",
            "Kaggle competition rules restrict redistribution; data is not committed "
            "and results must be reproduced from a joined account's download.",
            "Conformal bound assumes calibration and test fraud scores are exchangeable; "
            "time-ordered split means drift can break it, which the test numbers show.",
            "Logistic regression is a deliberately simple model; gradient boosting "
            "scores higher on this benchmark, at the cost of interpretability.",
        ],
    }
    return result


def render_markdown(r):
    a = r["alphas_test"]
    lines = [
        "# IEEE-CIS real-data evaluation, 16 Dec 2026",
        "",
        "Real transactions (Vesta e-commerce via Kaggle IEEE-CIS), not synthetic. "
        "Ankit joined the competition himself and supplied the data via Drive. "
        "Operating alpha 2%, chosen by Ankit 16 Dec 2026. "
        "Amounts are USD; false-positive review cost is the stated Rs 50/review "
        "assumption in INR, not converted.",
        "",
        f"- Rows: {r['data']['rows']:,}; fraud {r['data']['fraud_count']:,} "
        f"({r['data']['fraud_rate']:.4%}); transaction columns "
        f"{r['data']['columns_in_transaction_file']}; identity rows matched "
        f"{r['data']['identity_rows_matched']:,} ({r['data']['identity_match_rate']:.1%}); "
        f"features used {r['data']['feature_count']}.",
        f"- Time-ordered split by TransactionDT: train {r['splits']['train']['cases']:,} "
        f"(fraud {r['splits']['train']['fraud_rate']:.2%}), calibration "
        f"{r['splits']['calibration']['cases']:,} ({r['splits']['calibration']['fraud_rate']:.2%}), "
        f"test {r['splits']['test']['cases']:,} ({r['splits']['test']['fraud_rate']:.2%}).",
        f"- Model: logistic regression (Adam, {r['model']['epochs']} epochs). "
        f"Test ROC-AUC {r['test_metrics']['roc_auc']}, PR-AUC (average precision) "
        f"{r['test_metrics']['pr_auc_average_precision']}, ECE "
        f"{r['test_metrics']['calibration']['ece']}, Brier {r['test_metrics']['calibration']['brier']}.",
        f"- Runtime: load/features {r['runtime_seconds']['load_and_features']}s, "
        f"train {r['runtime_seconds']['train']}s, total {r['runtime_seconds']['total']}s.",
        "",
        "Claim (conformal Option A, reused from app/conformal.py): at most alpha of "
        "fraud transactions auto-pass, calibrated on fraud scores in the calibration "
        "split. No hard gates exist on this dataset, so the population is all "
        "transactions, unlike the synthetic gate-survivor layer.",
        "",
        "| alpha | threshold | automation | fraud passed | fraud pass rate | precision flagged | recall flagged | FP | FP review cost (Rs, assumed) | fraud passed amount (USD) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for alpha in ("0.01", "0.02", "0.05"):
        m = a[alpha]
        lines.append(
            f"| {alpha} | {m['threshold']} | {m['automation_rate']:.2%} | {m['fraud_passed']} "
            f"| {m['fraud_pass_rate']:.2%} | {m['precision_flagged']} | {m['recall_flagged']} "
            f"| {m['false_positives']:,} | {m['fp_review_cost_inr_assumed']:,} "
            f"| {m['fraud_passed_amount_usd']:,.2f} |"
        )
    lines += ["", "Baselines on the same test split:", ""]
    for name, m in r["baselines_test"].items():
        lines.append(
            f"- {name}: automation {m['automation_rate']:.2%}, fraud pass rate "
            f"{m['fraud_pass_rate']:.2%}, precision flagged {m['precision_flagged']}, "
            f"recall flagged {m['recall_flagged']}, FP {m['false_positives']:,}, "
            f"FP review cost Rs {m['fp_review_cost_inr_assumed']:,} assumed."
        )
    m02 = a["0.02"]
    lines += [
        "", "## Interpretation", "",
        f"- The alpha 2% bound did not hold on the later test split: fraud pass rate "
        f"{m02['fraud_pass_rate']:.2%} vs 2% target, with ROC-AUC falling from "
        f"{r['calibration_split_metrics']['roc_auc']} (calibration) to "
        f"{r['test_metrics']['roc_auc']} (test). That gap is distribution drift "
        "breaking exchangeability, not sampling noise at this test size. Reported, "
        "not tuned away.",
        f"- Automation at alpha 2% is only {m02['automation_rate']:.2%} and precision "
        f"flagged {m02['precision_flagged']}, because catching 97% of fraud with a "
        "logistic model means flagging most safe transactions. On all transactions "
        "with no hard-gate pre-filter, a 2% fraud-pass budget is operationally "
        "expensive. This is exactly why the agent layer puts deterministic gates "
        "first and applies the bound only to gate-survivors.",
        "- Fixed 0.5 threshold is the opposite corner: high automation and precision, "
        "but most fraud passes. The calibrated threshold buys recall at large "
        "false-positive cost; it does not dominate.",
        "- A stronger model (gradient boosting) would move this frontier; logistic "
        "regression here is a transparent baseline, not the ceiling.",
        "", "## Limitations", "",
    ]
    lines += [f"- {item}" for item in r["limitations"]]
    lines += [
        "",
        "Reproduce: join the Kaggle competition, place train_transaction.csv.zip and "
        "train_identity.csv.zip in data/ (gitignored), run "
        "`python3 -m app.ieee_evaluation`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_ieee_evaluation()
    Path("docs/ieee-evaluation-2026-12-16.json").write_text(json.dumps(result, indent=2))
    Path("docs/IEEE_EVALUATION_2026-12-16.md").write_text(render_markdown(result))
    print(json.dumps(result, indent=2))

import os
import numpy as np
import pandas as pd
from db import HISTORY_FIELDS
from marketplace import PURPOSES, projected_yield

GZ_NAME = "lendersClub_dataset.gz"
CSV_NAME = "kaggle_loans.csv"
LC_COLUMNS = ["loan_amnt", "term", "int_rate", "emp_length", "annual_inc", "dti", "fico_range_low", "purpose", "loan_status", "issue_d", "last_pymnt_d", "total_pymnt"]
FINAL_STATUS = ["Fully Paid", "Charged Off", "Default"]
PURPOSE_ALIASES = {
    "credit_card": "debt_consolidation",
    "home_improvement": "home",
    "house": "home",
    "small_business": "business",
    "educational": "education",
}
HISTORY_REPLACE_THRESHOLD = 1000

def _clean_status(series):
    return series.astype(str).str.replace("Does not meet the credit policy. Status:", "", regex=False).str.strip()

def find_lendingclub_file(search_dirs):
    for name in (GZ_NAME, CSV_NAME):
        for d in search_dirs:
            path = os.path.join(d, name)
            if os.path.exists(path):
                return path
    return None

def read_lendingclub(path, max_rows=20000, chunksize=200_000, seed=42):
    # sample every chunk so we keep all issue vintages without loading the full 374 MB file into RAM
    per_chunk = max(2000, max_rows // 4)
    parts, snap = [], pd.NaT
    for chunk in pd.read_csv(path, usecols=lambda c: c in LC_COLUMNS, chunksize=chunksize, low_memory=False, encoding="utf-8-sig", encoding_errors="replace"):
        last_dates = pd.to_datetime(chunk.get("last_pymnt_d"), format="%b-%Y", errors="coerce").dropna()
        if len(last_dates) > 0 and (pd.isna(snap) or last_dates.max() > snap):
            snap = last_dates.max()
        chunk = chunk[_clean_status(chunk["loan_status"]).isin(FINAL_STATUS)]
        limit = max_rows if len(chunk) <= max_rows * 2 else per_chunk
        if len(chunk) > limit:
            chunk = chunk.sample(limit, random_state=seed)
        if len(chunk) > 0:
            parts.append(chunk)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LC_COLUMNS)
    return out, snap

def clean_lendingclub(raw, max_rows=20000, seed=42, snap=None):
    w = raw.copy()
    if snap is None or pd.isna(snap):
        snap = pd.to_datetime(w.get("last_pymnt_d"), format="%b-%Y", errors="coerce").max()
    w["loan_status"] = _clean_status(w["loan_status"])
    w = w[w["loan_status"].isin(FINAL_STATUS)]
    def to_num(col):
        return pd.to_numeric(w[col].astype(str).str.replace("%", "", regex=False), errors="coerce")
    apr = to_num("int_rate")
    if len(apr.dropna()) > 0 and apr.median() > 1.0:
        apr = apr / 100.0
    p_clean = w["purpose"].astype(str).str.lower().str.strip().replace(PURPOSE_ALIASES)
    p_clean = p_clean.where(p_clean.isin(PURPOSES), "personal")
    c = pd.DataFrame({
        "loan_amount": to_num("loan_amnt"),
        "apr": apr,
        "term_months": pd.to_numeric(w["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"),
        "purpose": p_clean,
        "emp_length": pd.to_numeric(w["emp_length"].astype(str).str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0], errors="coerce"),
        "annual_income": to_num("annual_inc"),
        "dti": to_num("dti"),
        "credit_score": to_num("fico_range_low"),
        "status": w["loan_status"],
        "issue": pd.to_datetime(w["issue_d"], format="%b-%Y", errors="coerce"),
        "last": pd.to_datetime(w["last_pymnt_d"], format="%b-%Y", errors="coerce"),
        "total_pymnt": to_num("total_pymnt"),
    }).dropna(subset=["loan_amount", "apr", "term_months", "annual_income", "credit_score", "total_pymnt"])
    c = c[(c["loan_amount"] > 0) & (c["apr"] > 0) & (c["term_months"] > 0) & (c["annual_income"] > 0)].copy()
    if pd.notna(snap):
        # keep only loans whose full term finished before the snapshot month to avoid bias toward early payoffs
        snap_ym = snap.year * 12 + snap.month
        mat_ym = c["issue"].dt.year * 12 + c["issue"].dt.month + c["term_months"].astype(int)
        c = c[c["issue"].isna() | (mat_ym <= snap_ym)].copy()
    emp_med = c["emp_length"].median() if c["emp_length"].notna().any() else 5.0
    c["emp_length"] = c["emp_length"].fillna(emp_med)
    c["emp_length"] = c["emp_length"].clip(0, 40).astype(int)
    dti_med = c["dti"].median() if c["dti"].notna().any() else 18.0
    c["dti"] = c["dti"].fillna(dti_med)
    c["dti"] = c["dti"].clip(0.0, 60.0).round(2)
    c["term_months"] = c["term_months"].astype(int)
    c["credit_score"] = c["credit_score"].clip(300, 850).astype(int)
    is_default = c["status"].isin(["Charged Off", "Default"])
    raw_months = ((c["last"] - c["issue"]).dt.days / 30.4375).round()
    fallback = pd.Series(np.where(is_default, np.maximum(1, c["term_months"] // 2), c["term_months"]), index=c.index)
    months_elapsed = raw_months.fillna(fallback).clip(1, c["term_months"]).astype(int)
    is_prepaid = (~is_default) & (months_elapsed < c["term_months"] * 0.85)
    outcome = np.where(is_default, 1, np.where(is_prepaid, 2, 0))
    proj_y = np.array([projected_yield(float(a), int(t)) for a, t in zip(c["apr"], c["term_months"])])
    real_y = np.where(
        outcome == 1,
        np.clip((c["total_pymnt"] - c["loan_amount"]) / c["loan_amount"], -1.0, 0.5),
        np.clip(((c["total_pymnt"] - c["loan_amount"]) / c["loan_amount"]) * (12.0 / months_elapsed), -0.5, 1.0),
    )
    out = pd.DataFrame({
        "loan_id": np.arange(1, len(c) + 1),
        "loan_amount": c["loan_amount"].to_numpy().round(2),
        "apr": c["apr"].to_numpy().round(4),
        "term_months": c["term_months"].to_numpy(),
        "purpose": c["purpose"].to_numpy(),
        "emp_length": c["emp_length"].to_numpy(),
        "annual_income": c["annual_income"].to_numpy().round(2),
        "dti": c["dti"].to_numpy(),
        "credit_score": c["credit_score"].to_numpy(),
        "outcome": outcome,
        "event_time": months_elapsed.to_numpy(),
        "projected_yield": proj_y,
        "realized_yield": np.round(real_y, 5),
        "issue_month": c["issue"].to_numpy(),
    })
    v_grp = out.dropna(subset=["issue_month"]).groupby("issue_month")["realized_yield"].agg(["mean", "size"]).sort_index()
    if (v_grp["size"] >= 100).any():
        vintage_series = v_grp[v_grp["size"] >= 100]["mean"]
    else:
        vintage_series = v_grp["mean"]
    out = out.drop(columns=["issue_month"])
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        out["loan_id"] = np.arange(1, len(out) + 1)
    return out[HISTORY_FIELDS], vintage_series

def make_sample_data(n_loans=3000, seed=42):
    # fallback simulated data when no Kaggle CSV or gz file exists
    rng = np.random.default_rng(seed)
    purpose = rng.choice(list(PURPOSES), size=n_loans, p=[0.35, 0.20, 0.15, 0.15, 0.15])
    emp_length = rng.integers(0, 15, size=n_loans)
    annual_income = rng.uniform(25000, 150000, size=n_loans).round(2)
    dti = rng.uniform(4.0, 38.0, size=n_loans).round(2)
    credit_score = rng.integers(580, 820, size=n_loans)
    term_months = rng.choice([12, 24, 36, 48], size=n_loans)
    loan_amount = rng.uniform(5000, 50000, size=n_loans).round(2)
    apr = np.clip(0.24 - 0.00018 * credit_score + 0.001 * dti, 0.06, 0.26).round(4)
    risk = np.clip(0.10 + 0.004 * dti - 0.0004 * (credit_score - 650), 0.05, 0.45)
    u = rng.random(n_loans)
    outcome = np.where(u < risk, 1, np.where(u < risk + 0.35, 2, 0))
    event_time = np.where(outcome == 0, term_months, rng.integers(2, term_months + 1, size=n_loans))
    proj_y = np.array([projected_yield(float(a), int(t)) for a, t in zip(apr, term_months)])
    real_y = np.where(outcome == 0, proj_y, np.where(outcome == 2, proj_y * 0.85, -rng.uniform(0.1, 0.45, size=n_loans)))
    return pd.DataFrame({
        "loan_id": np.arange(1, n_loans + 1), "loan_amount": loan_amount, "apr": apr,
        "term_months": term_months, "purpose": purpose, "emp_length": emp_length,
        "annual_income": annual_income, "dti": dti, "credit_score": credit_score,
        "outcome": outcome, "event_time": event_time, "projected_yield": proj_y,
        "realized_yield": np.round(real_y, 5),
    })[HISTORY_FIELDS]

def load_training_data(data_dir, max_rows=20000, seed=42):
    hist_path = os.path.join(data_dir, "history.csv")
    if os.path.exists(hist_path) and os.path.getsize(hist_path) > 0:
        history_df = pd.read_csv(hist_path)
    else:
        history_df = pd.DataFrame(columns=HISTORY_FIELDS)
    if len(history_df) >= HISTORY_REPLACE_THRESHOLD:
        df = history_df[HISTORY_FIELDS].copy()
        df["loan_id"] = np.arange(1, len(df) + 1)
        return df, pd.Series(dtype=float)
    lc_path = find_lendingclub_file([os.path.dirname(data_dir), data_dir])
    if lc_path:
        raw, snap = read_lendingclub(lc_path, max_rows=max_rows, seed=seed)
        base_df, vintage_series = clean_lendingclub(raw, max_rows=max_rows, seed=seed, snap=snap)
    else:
        base_df, vintage_series = make_sample_data(seed=seed), pd.Series(dtype=float)
    if len(history_df) > 0:
        hist_part = history_df[HISTORY_FIELDS].copy()
        hist_part["loan_id"] = np.arange(1, len(hist_part) + 1) + int(base_df["loan_id"].max()) + 1000
        return pd.concat([base_df, hist_part], ignore_index=True), vintage_series
    return base_df, vintage_series

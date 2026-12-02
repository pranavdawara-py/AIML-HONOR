import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
PLOTS_DIR = os.path.join(DATA_DIR, "plots")
MODELS_DIR = os.path.join(DATA_DIR, "models")
NUM_COLS = ["loan_amount", "apr", "term_months", "emp_length", "annual_income", "dti", "credit_score"]

def train_classifier(df=None, data_dir=DATA_DIR, quiet=False):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from loan_data import load_training_data

    models_dir = os.path.join(data_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    if df is None:
        df, _ = load_training_data(data_dir, max_rows=20000, seed=42)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df[NUM_COLS + ["purpose"]], df["outcome"].to_numpy(),
        test_size=0.25, stratify=df["outcome"], random_state=42
    )
    def make_pipe(mdl):
        pre = ColumnTransformer([("n", StandardScaler(), NUM_COLS), ("c", OneHotEncoder(handle_unknown="ignore"), ["purpose"])])
        return Pipeline([("pre", pre), ("m", mdl)])

    if quiet:
        rf = CalibratedClassifierCV(RandomForestClassifier(300, min_samples_leaf=30, random_state=42), cv=3, method="sigmoid")
        model = make_pipe(rf).fit(X_tr, y_tr)
        model_file = os.path.join(models_dir, "outcome_classifier.joblib")
        joblib.dump(model, model_file)
        return model

    candidates = {
        "prior": DummyClassifier(strategy="prior"),
        "multinomial_logit": LogisticRegression(max_iter=2000),
        "rf_leaf30_calibrated": CalibratedClassifierCV(RandomForestClassifier(300, min_samples_leaf=30, random_state=42), cv=3, method="sigmoid"),
        "hgb_depth3": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=42),
    }
    scores, fitted = {}, {}
    for name, mdl in candidates.items():
        pipe = make_pipe(mdl).fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)
        top = np.argsort(-probs[:, 1])[:len(y_te) // 10]
        scores[name] = {
            "log_loss": round(log_loss(y_te, probs, labels=[0, 1, 2]), 4),
            "auc_ovr": round(roc_auc_score(y_te, probs, multi_class="ovr"), 4) if name != "prior" else 0.5,
            "brier_default": round(brier_score_loss(y_te == 1, probs[:, 1]), 4),
            "top_decile_def_rate": round(float((y_te[top] == 1).mean()), 4),
        }
        fitted[name] = pipe
    print(f"Base default rate in test: {(y_te == 1).mean():.3f}")
    print(pd.DataFrame(scores).T)
    model_file = os.path.join(models_dir, "outcome_classifier.joblib")
    joblib.dump(fitted["rf_leaf30_calibrated"], model_file)
    print("Saved classifier to:", os.path.relpath(model_file, os.path.dirname(data_dir)))
    return fitted["rf_leaf30_calibrated"]

def run_stats(df, vintage_series, rng):
    from itertools import product
    from patsy import dmatrix
    import statsmodels.api as sm
    from statsmodels.duration.hazard_regression import PHReg
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller

    patsy_df = df.copy()
    rare_p = patsy_df["purpose"].value_counts()
    patsy_df["purpose"] = patsy_df["purpose"].replace({k: "personal" for k in rare_p[rare_p < 50].index})
    base_rhs = "C(purpose, Sum) + bs(emp_length, df=4) + C(purpose, Sum) * bs(dti, df=4)"
    X_patsy = dmatrix(base_rhs, data=patsy_df, return_type="dataframe")
    print("Design matrix shape:", X_patsy.shape, "| rank:", np.linalg.matrix_rank(X_patsy.to_numpy()))

    y_default = (df["outcome"] == 1).astype(int)
    y_prepay = (df["outcome"] == 2).astype(int)
    logit_def = sm.Logit(y_default, X_patsy).fit(method="newton", maxiter=100, disp=False)
    logit_pre = sm.Logit(y_prepay, X_patsy).fit(method="newton", maxiter=100, disp=False)
    print("Logit Default AIC:", round(logit_def.aic, 1), "| Prepay AIC:", round(logit_pre.aic, 1), "| converged:", logit_def.mle_retvals["converged"], logit_pre.mle_retvals["converged"])

    X_cox = X_patsy.drop(columns=["Intercept"])
    cox_def = PHReg(df["event_time"].clip(lower=1), X_cox, status=y_default).fit()
    cox_pre = PHReg(df["event_time"].clip(lower=1), X_cox, status=y_prepay).fit()
    print("Cox Default LL:", round(cox_def.llf, 1), "| Prepay LL:", round(cox_pre.llf, 1))

    ols_rhs = base_rhs + " + apr + term_months + bs(credit_score, df=4) + np.log(loan_amount) + np.log(annual_income)"
    ols_all = sm.OLS(patsy_df["realized_yield"], dmatrix(ols_rhs, patsy_df, return_type="dataframe")).fit()
    non_def = patsy_df[patsy_df["outcome"] != 1]
    X_nd = dmatrix(ols_rhs, non_def, return_type="dataframe")
    ols_nd = sm.OLS(non_def["realized_yield"], X_nd).fit()
    ols_nd_hc3 = sm.OLS(non_def["realized_yield"], X_nd).fit(cov_type="HC3")
    jb_p = jarque_bera(ols_nd.resid)[1]
    bp_p = het_breuschpagan(ols_nd.resid, X_nd)[1]
    print(f"OLS R2 -> all loans: {ols_all.rsquared:.4f} | non-defaulted: {ols_nd.rsquared:.4f} | JB p={jb_p:.4g} | BP p={bp_p:.4g} | max HC3/SE ratio={float((ols_nd_hc3.bse / ols_nd.bse).max()):.2f}")

    if len(vintage_series) >= 18:
        ts_vals = vintage_series.asfreq("MS").interpolate()
    else:
        ts_vals = pd.Series(0.06 + 0.005 * np.sin(np.arange(48) / 4.0) + rng.normal(0.0, 0.003, 48))
    d = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while d < 2 and float(adfuller(ts_vals.diff(d).dropna() if d else ts_vals)[1]) > 0.05:
            d += 1
        best_fit, best_order = None, None
        for p, q in product(range(3), range(3)):
            try:
                m = ARIMA(ts_vals, order=(p, d, q)).fit()
                if best_fit is None or m.aic < best_fit.aic:
                    best_fit, best_order = m, (p, d, q)
            except Exception:
                continue
    lb = acorr_ljungbox(best_fit.resid.iloc[d:], lags=[min(12, max(2, len(ts_vals) // 4))], model_df=best_order[0] + best_order[2])
    print(f"ARIMA{best_order} AIC={best_fit.aic:.1f} | Ljung-Box p={float(lb['lb_pvalue'].iloc[0]):.4f}")

def run_yield_benchmark(df, rng):
    from yield_engine import (
        LOAN_DTYPE, build_waterfall_cashflows, contract_irr, irr_gu,
        memmap_portfolio_irr, portfolio_irr_parallel, portfolio_irr_serial,
        store_portfolio_hdf5, ufunc_stride_stats,
    )

    n_loans = len(df)
    max_term = int(df["term_months"].max())
    surv_rates = rng.uniform(0.988, 1.0, size=(n_loans, max_term))
    inv_weights = rng.dirichlet(np.ones(4), size=n_loans)
    principals = df["loan_amount"].to_numpy()
    aprs = df["apr"].to_numpy()
    terms = df["term_months"].to_numpy(dtype=np.int64)
    loan_cf, waterfalls = build_waterfall_cashflows(principals, aprs, terms, surv_rates, inv_weights)
    print("Waterfall shape:", waterfalls.shape, "| Strides info:", ufunc_stride_stats(loan_cf, inv_weights))

    cf_matrix = np.hstack([(-principals)[:, None], loan_cf])
    r = aprs / 12.0
    emis = principals * (r * (1 + r) ** terms) / ((1 + r) ** terms - 1)
    portfolio_irr_serial(cf_matrix[:5])
    portfolio_irr_parallel(cf_matrix[:5])
    t0 = time.perf_counter()
    irr_ser = portfolio_irr_serial(cf_matrix)
    t_ser = time.perf_counter() - t0
    t1 = time.perf_counter()
    irr_par = portfolio_irr_parallel(cf_matrix)
    t_par = time.perf_counter() - t1
    t2 = time.perf_counter()
    irr_vec = contract_irr(principals, emis, terms)
    t_vec = time.perf_counter() - t2
    irr_g = irr_gu(cf_matrix)
    print(f"IRR timings ({n_loans} loans) -> serial: {t_ser:.4f}s | parallel: {t_par:.4f}s | @vectorize: {t_vec:.4f}s")
    print(f"Max diff serial vs parallel: {np.nanmax(np.abs(irr_ser - irr_par)):.2e} | guvectorize diff: {np.nanmax(np.abs(irr_par - irr_g)):.2e}")

    memmap_irr = memmap_portfolio_irr(cf_matrix, path=os.path.join(DATA_DIR, "payments.dat"))
    meta = np.zeros(n_loans, dtype=LOAN_DTYPE)
    meta["loan_id"] = df["loan_id"]
    meta["principal"] = principals
    meta["apr"] = aprs
    meta["term"] = terms
    meta["outcome"] = df["outcome"]
    loaded_meta, loaded_irr = store_portfolio_hdf5(meta, cf_matrix, memmap_irr, path=os.path.join(DATA_DIR, "portfolio.h5"))
    # contract IRR is higher because portfolio cash flows decay with monthly survival rates
    print("HDF5 loaded records:", len(loaded_meta), "| Mean IRR:", round(float(np.nanmean(loaded_irr) * 100), 2), "% | Contract IRR mean:", round(float(np.nanmean(irr_vec) * 100), 2), "%")

def make_plots(df, show_plots=False):
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_df = df.assign(
        risk_band=pd.cut(df["credit_score"], bins=[0, 640, 720, 900], labels=["HIGH", "MEDIUM", "LOW"]),
        yield_spread=df["realized_yield"] - df["projected_yield"],
        outcome_label=df["outcome"].map({0: "Repaid", 1: "Defaulted", 2: "Prepaid"}),
    )
    g = sns.FacetGrid(plot_df, col="purpose", hue="risk_band", col_wrap=3, height=3.2)
    g.map_dataframe(sns.scatterplot, x="projected_yield", y="realized_yield", alpha=0.45, s=18)
    for ax in g.axes.flat:
        ax.axline((0.05, 0.05), slope=1.0, color="black", linestyle="--", linewidth=0.9)
    g.add_legend()
    g.fig.suptitle("Projected vs Realized Yield by Purpose and Risk Band", y=1.03)
    facet_path = os.path.join(PLOTS_DIR, "yield_facetgrid.png")
    g.savefig(facet_path, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.boxplot(data=plot_df, x="outcome_label", y="yield_spread", hue="risk_band", ax=axes[0])
    axes[0].set_title("Realized Minus Projected Yield by Outcome")
    sns.kdeplot(data=plot_df, x="realized_yield", hue="risk_band", fill=True, alpha=0.3, ax=axes[1])
    axes[1].set_title("Realized Yield Distribution by Risk Band")
    fig.tight_layout()
    diag_path = os.path.join(PLOTS_DIR, "yield_diagnostics.png")
    fig.savefig(diag_path, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close("all")
    print("Saved plots:", os.path.relpath(facet_path, BASE_DIR), "and", os.path.relpath(diag_path, BASE_DIR))

def run_spark_and_dl(csv_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    import lendwise_etl
    from lendwise_etl.pipeline import run_spark_pipeline

    print("Using package:", lendwise_etl.__file__.split("site-packages" + os.sep)[-1])
    parquet_path = os.path.join(DATA_DIR, "spark_features.parquet")
    spark_out = run_spark_pipeline(csv_path, parquet_path, explain_plan=True)
    print("Spark Audit:", spark_out["audit"])
    print("RDD Sample Total Principal:", round(spark_out["rdd_sample_total"], 2))
    print(spark_out["cohort_metrics"].head(8))

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
    warnings.filterwarnings("ignore", message=".*not writable.*")
    import torch
    torch.set_num_threads(1)
    from torch import nn
    from fastai.tabular.all import Categorify, FillMissing, Normalize, RandomSplitter, RegressionBlock, TabularPandas, tabular_learner

    spark_df = pd.read_parquet(parquet_path)
    dl_cols = NUM_COLS + ["purpose", "udf_expected_yield"]
    dl_num = NUM_COLS + ["udf_expected_yield"]
    spark_df["purpose"] = spark_df["purpose"].astype(str)
    spark_df[dl_num + ["realized_yield"]] = spark_df[dl_num + ["realized_yield"]].astype(float)
    # exclude defaults so both networks learn continuous contract yield rather than unpredictable -36% spikes
    dl_data = spark_df[spark_df["outcome"] != 1].reset_index(drop=True)
    tr_df, te_df = train_test_split(dl_data, test_size=0.25, random_state=42)

    pre = ColumnTransformer([("n", StandardScaler(), dl_num), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["purpose"])])
    X_tr_t = torch.tensor(pre.fit_transform(tr_df[dl_cols]), dtype=torch.float32)
    X_te_t = torch.tensor(pre.transform(te_df[dl_cols]), dtype=torch.float32)
    y_tr_t = torch.tensor(tr_df["realized_yield"].to_numpy(), dtype=torch.float32)[:, None]
    y_te_np = te_df["realized_yield"].to_numpy()

    small_ds = len(tr_df) < 5000
    bs = 64 if small_ds else 256
    pt_epochs = 35 if small_ds else 15
    fa_epochs = 20 if small_ds else 8
    fa_lr = 3e-3 if small_ds else 1e-2

    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(X_tr_t.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for _ in range(pt_epochs):
        perm = torch.randperm(len(X_tr_t))
        for i in range(0, len(X_tr_t), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            nn.functional.mse_loss(net(X_tr_t[b]), y_tr_t[b]).backward()
            opt.step()
    pt_time = time.perf_counter() - t0
    with torch.no_grad():
        p_torch = net(X_te_t).numpy().ravel()

    to = TabularPandas(
        tr_df[dl_cols + ["realized_yield"]].reset_index(drop=True),
        procs=[Categorify, FillMissing, Normalize],
        cat_names=["purpose"],
        cont_names=dl_num,
        y_names="realized_yield",
        y_block=RegressionBlock(),
        splits=RandomSplitter(0.2, seed=42)(range(len(tr_df))),
    )
    dls = to.dataloaders(bs=bs, num_workers=0)
    learn = tabular_learner(dls, layers=[64, 32], metrics=None)
    t1 = time.perf_counter()
    with learn.no_bar(), learn.no_logging():
        learn.fit_one_cycle(fa_epochs, fa_lr)
        p_fast = learn.get_preds(dl=learn.dls.test_dl(te_df[dl_cols].reset_index(drop=True)))[0].numpy().ravel()
    fa_time = time.perf_counter() - t1

    # PyTorch trains on full tr_df while FastAI holds out 20% for validation
    p_base = np.full(len(y_te_np), tr_df["realized_yield"].mean())
    rows = []
    for name, preds, secs in (("Mean Baseline", p_base, 0.0), ("PyTorch MLP", p_torch, pt_time), ("FastAI Tabular", p_fast, fa_time)):
        rows.append({"Model": name, "MAE": round(mean_absolute_error(y_te_np, preds), 5), "RMSE": round(float(np.sqrt(mean_squared_error(y_te_np, preds))), 5), "Test_R2": round(r2_score(y_te_np, preds), 4), "Time_Sec": round(secs, 2)})
    print(pd.DataFrame(rows))

def run_analysis(show_plots=False):
    from loan_data import load_training_data

    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    print("\n[1/6] Loading training dataset...")
    df, vintage_series = load_training_data(DATA_DIR, max_rows=20000, seed=42)
    csv_path = os.path.join(DATA_DIR, "training_loans.csv")
    df.to_csv(csv_path, index=False)
    print(f"Loaded {len(df)} loans ({len(vintage_series)} vintage months)")
    print(df["outcome"].value_counts().rename({0: "repaid", 1: "defaulted", 2: "prepaid"}))

    print("\n[2/6] Running Patsy, Logit, Cox PHReg, OLS & ARIMA...")
    run_stats(df, vintage_series, rng)

    print("\n[3/6] Training calibrated outcome classifier...")
    train_classifier(df=df, data_dir=DATA_DIR)

    print("\n[4/6] Running vectorized waterfall, Numba IRR & HDF5/memmap...")
    run_yield_benchmark(df, rng)

    print("\n[5/6] Saving Seaborn diagnostic plots...")
    make_plots(df, show_plots=show_plots)

    print("\n[6/6] Running PySpark ETL & PyTorch vs FastAI comparison...")
    run_spark_and_dl(csv_path)

if __name__ == "__main__":
    run_analysis(show_plots=False)

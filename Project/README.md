# LendWise

LendWise is my Assignment 10 project for Advanced Python for Machine Learning (tested on Python 3.14 and pandas 3.0). It simulates a local P2P lending marketplace in the terminal with registration/login, virtual wallet deposit and withdraw, loan listings, 1% commission bids, fractional note matching, repayments/prepayments/defaults, and trust scores (starts at 650, +15 on full repay, -50 on default).

## Unit Mapping

| Unit | Topics Covered | Files |
|---|---|---|
| Unit I | OOP hierarchy/factory, exceptions, SQLite, Pandas chaining | `marketplace.py`, `db.py`, `main.py` |
| Unit II | Patsy contrasts & splines, Logit, Cox PHReg, OLS, ARIMA, sklearn Pipeline | `loan_data.py`, `modeling_and_plots.ipynb` |
| Unit III | Strides, broadcasting, `multiply.accumulate`/`outer`/`reduceat`, Numba `@vectorize`/`@guvectorize` | `yield_engine.py`, `main.py`, `modeling_and_plots.ipynb` |
| Unit IV | Structured arrays, `@njit(parallel=True)`, `np.memmap`, HDF5, Seaborn plots | `yield_engine.py`, `modeling_and_plots.ipynb` |
| Unit V | Packaged PySpark ETL (`.whl`, RDD, UDF, `explain`), PyTorch vs FastAI | `spark_etl_pkg/`, `modeling_and_plots.ipynb` |

## Where Data Is Stored

- SQLite (`data/lendwise.db`): user accounts, balances, trust scores, listings, bids, fractional notes, and repayments.
- CSV / JSON (`data/exports/`, `data/history.csv`, `lendersClub_dataset.gz`): auction exports for Pandas reconciliation, finished platform loans in `history.csv`, and LendingClub data merged with `history.csv` until `history.csv` hits 1,000 rows.
- Memmap / HDF5 (`data/payments.dat`, `data/portfolio.h5`): large loan payment arrays, structured metadata, and Numba IRRs.
- Parquet / Joblib (`data/spark_features.parquet`, `data/models/outcome_classifier.joblib`): PySpark pipeline output and the trained sklearn classifier loaded by the CLI.

## Setup and Run

Requires Python 3.14 (or 3.11+) and Java JDK 11 or 17 on `PATH` / `JAVA_HOME` for local PySpark. Place `lendersClub_dataset.gz` in `Project/` (or `kaggle_loans.csv` in `Project/data/`); otherwise `loan_data.py` generates simulated base data.

```bash
cd Project
pip install -r requirements.txt
pip wheel ./spark_etl_pkg -w ./spark_etl_pkg/dist --no-deps
pip install ./spark_etl_pkg/dist/lendwise_etl-0.1.0-py3-none-any.whl --force-reinstall --no-deps
```

Run tests:

```bash
pytest test_lendwise.py
```

Run `modeling_and_plots.ipynb` first to train/save the classifier and inspect the models and plots, then start the CLI:

```bash
python main.py
```

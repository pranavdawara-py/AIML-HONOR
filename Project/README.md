# LendWise

LendWise is my Assignment 10 project for Advanced Python for Machine Learning. It simulates a local P2P lending marketplace in the terminal with registration/login, virtual wallet deposit and withdraw, loan listings, 1% commission bids, fractional note matching, repayments/prepayments/defaults, and trust scores (starts at 650, +15 on full repay, -50 on default).

## Unit Mapping

| Unit | Topics Covered | Files |
|---|---|---|
| Unit I | OOP hierarchy/factory, exceptions, SQLite, Pandas chaining | `marketplace.py`, `db.py`, `main.py` |
| Unit II | Patsy contrasts & splines, Logit, Cox PHReg, OLS, ARIMA, sklearn Pipeline | `loan_data.py`, `modeling_and_plots.py` |
| Unit III | Strides, broadcasting, `multiply.accumulate`/`outer`/`reduceat`, Numba `@vectorize`/`@guvectorize` | `yield_engine.py`, `main.py`, `modeling_and_plots.py` |
| Unit IV | Structured arrays, `@njit(parallel=True)`, `np.memmap`, HDF5, Seaborn plots | `yield_engine.py`, `modeling_and_plots.py` |
| Unit V | Packaged PySpark ETL (`.whl`, RDD, UDF, `explain`), PyTorch vs FastAI | `spark_etl_pkg/`, `modeling_and_plots.py` |

## Setup

Requires Python 3.14 (or 3.11+); Java JDK 11 or 17 on `PATH` / `JAVA_HOME` is also required for local PySpark in `modeling_and_plots.py` and `test_lendwise.py` (while `main.py` itself needs only Python). A 20,000 row sample from Kaggle's **LendingClub Loan Data** is already included in the repository (kept to the 12 used columns so it fits cleanly on GitHub instead of the full 392 MB)

```bash
cd Project
pip install -r requirements.txt
pip install ./spark_etl_pkg/dist/lendwise_etl-0.1.0-py3-none-any.whl --force-reinstall --no-deps
```

*(If rebuilding the wheel from source, run `pip wheel ./spark_etl_pkg -w ./spark_etl_pkg/dist --no-deps` first.)*

Run tests:

```bash
pytest test_lendwise.py
```

Run the application:

```bash
python main.py
```

*(To separately generate Seaborn plots and run full Unit II-V analytics, Spark ETL, and PyTorch vs FastAI benchmarks, run `python modeling_and_plots.py`.)*

## How to Operate for testing `main.py` (Step-by-Step)

On startup you see: `1. Register  2. Login  3. Portfolio & IRR Benchmark  4. Exit`.

1. **Register first (`1`):** Create at least two accounts (one borrower and one investor, since you cannot bid on your own listing). Enter name, a unique username, and password. Every new account starts with `balance = 0.00` and `trust_score = 650`.
2. **Run Portfolio & IRR Benchmark (`3`, optional):** No login needed. Benchmarks 1,500 simulated loans across NumPy waterfall broadcasting, Numba `@njit` / `@njit(parallel=True)` / `@vectorize` / `@guvectorize`, `np.memmap`, and HDF5.
3. **Login (`2`)** to open the user menu (`1. Wallet  2. Create Listing  3. Match My Listings  4. Browse & Invest  5. My Notes  6. Repay/Prepay/Default  7. Export & Reconcile  8. Logout`):
   - **Wallet (`1`):** Choose `1` to deposit or `2` to withdraw (minimum `0.01`). Borrowers need balance for interest/repayments, and investors need enough for `principal + 1% commission`.
   - **Create Listing (`2`, as Borrower):** Enter loan amount, APR `%` (`> 0` and `<= 100`), tenure in months (`1-120`), purpose (`debt_consolidation`, `business`, `education`, `home`, `personal`), employment years (`>= 0`), annual income, and DTI `%` (`>= 0`). Your current `trust_score` is saved as the listing's credit score.
   - **Browse & Invest (`4`, as another user / Investor):** If `data/models/outcome_classifier.joblib` does not exist yet, `main.py` trains and saves it automatically on first run, then prints `P(repaid/def/pre)` next to each open listing. Pick a listing id, investment principal (`<= remaining target`), and min acceptable APR `%` (`<= listing APR`). Confirm the `1%` commission + total debit; bids stay `PENDING` until matched.
   - **Match My Listings (`3`, back as Borrower):** Pick your listing, choose strategy (`1 = LowestAPRStrategy`, `2 = HighestAmountStrategy`), and choose whether to require full funding (`y/n` - prints a liquidity error if eligible bids fall short). Matched bids create `fractional_notes`, credit funded principal to the borrower, refund rejected/unfilled bids (with fee), and change fully funded listings to `ACTIVE`.
   - **My Notes (`5`, as Investor):** View all fractional notes, principal shares, and loan status.
   - **Repay / Prepay / Default (`6`, as Borrower):** Only `ACTIVE` (fully funded) listings appear here, and your wallet must cover the payment. Choose `1` Monthly EMI, `2` Partial Prepay, `3` Full Prepay, or `4` Mark Defaulted. Repayments split exact cents across all note holders; full repay/prepay adds `+15` to borrower `trust_score`, defaulting subtracts `-50` (clamped 300-850), and finished loans append to `data/history.csv`.
   - **Export & Reconcile (`7`):** Writes `listings.json`, `notes.csv`, and `repayments.csv` under `data/exports/`, reconciles payouts via Pandas method chaining, and prints note balances + status pivot table.
   - **Logout (`8`):** Returns to the main menu (use `4` there to exit and close SQLite).

## Where Data Is Stored

- `data/lendwise.db`: SQLite database for users, wallets, trust scores, listings, bids, fractional notes, and repayments.
- `data/exports/`, `data/history.csv`, `data/kaggle_loans.csv`: auction CSV/JSON exports, finished platform loans, and the included 20,000-row Kaggle LendingClub sample (merged with `history.csv` until `history.csv` reaches 1,000 rows).
- `data/payments.dat`, `data/portfolio.h5`: out-of-core memmap and compressed HDF5 portfolio storage.
- `data/spark_features.parquet`, `data/models/outcome_classifier.joblib`, `data/plots/`: PySpark features, auto-trained sklearn classifier, and Seaborn PNGs.

import os
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from db import Database
from loan_data import clean_lendingclub
from marketplace import (
    COMMISSION_RATE, AuctionEngine, BorrowerListing, InsufficientLiquidityError,
    InvestorBid, calc_emi, export_auction_files, load_auction_files, reconcile_payouts,
)
from yield_engine import (
    LOAN_DTYPE, build_waterfall_cashflows, contract_irr, irr_gu,
    memmap_portfolio_irr, portfolio_irr_parallel, portfolio_irr_serial, store_portfolio_hdf5,
)

@pytest.fixture
def tmp_db(tmp_path):
    db = Database(str(tmp_path / "test.db"), history_path=str(tmp_path / "history.csv"))
    yield db
    db.close()

def test_auth_and_bad_amounts(tmp_db):
    uid = tmp_db.register_user("Investor One", "inv1", "pass123")
    user = tmp_db.login_user("inv1", "pass123")
    assert user is not None
    assert "password_hash" not in user
    assert user["trust_score"] == 650
    assert tmp_db.login_user("inv1", "wrong") is None
    for bad in (float("nan"), float("inf"), 0.004, -10.0):
        with pytest.raises(ValueError):
            tmp_db.deposit(uid, bad)
    assert tmp_db.deposit(uid, 500.0) == 500.0

def test_commission_and_exact_repayment_split(tmp_db):
    b_id = tmp_db.register_user("Borrower", "b1", "pw")
    invs = [tmp_db.register_user(f"Inv{k}", f"i{k}", "pw") for k in range(3)]
    for i in invs:
        tmp_db.deposit(i, 1000.0)
    lid = tmp_db.create_listing(b_id, 900.0, 0.12, 12, "home", 3, 15.0, 400000.0)
    _, fee, debit = tmp_db.place_bid(lid, invs[0], 300.0, 0.11)
    assert fee == round(300.0 * COMMISSION_RATE, 2)
    assert debit == 303.0
    tmp_db.place_bid(lid, invs[1], 300.0, 0.11)
    tmp_db.place_bid(lid, invs[2], 300.0, 0.11)
    bids = [InvestorBid(r["bid_id"], lid, r["investor_id"], r["amount"], r["min_apr"]) for r in tmp_db.get_listing_bids(lid)]
    notes, upd, ref = AuctionEngine().match_bids(BorrowerListing(lid, b_id, 900.0, 0.12, 12), bids, require_full=True)
    tmp_db.save_auction_result(lid, notes, upd, ref)
    tmp_db.deposit(b_id, 50.0)
    tmp_db.record_repayment(lid, b_id, 100.01, 10.01)
    paid_sum = sum(r["principal_paid"] for r in tmp_db.export_tables_dict()["repayments"])
    assert round(paid_sum, 2) == 100.01

def test_trust_score_history_and_default(tmp_db):
    b1 = tmp_db.register_user("B1", "b1", "pw")
    b2 = tmp_db.register_user("B2", "b2", "pw")
    inv = tmp_db.register_user("Inv", "inv", "pw")
    tmp_db.deposit(inv, 5000.0)
    lids = []
    for b_id in (b1, b2):
        lid = tmp_db.create_listing(b_id, 1000.0, 0.12, 12, "personal", 2, 10.0, 300000.0)
        bid_id, _, _ = tmp_db.place_bid(lid, inv, 1000.0, 0.10)
        notes, upd, ref = AuctionEngine().match_bids(BorrowerListing(lid, b_id, 1000.0, 0.12, 12), [InvestorBid(bid_id, lid, inv, 1000.0, 0.10)])
        tmp_db.save_auction_result(lid, notes, upd, ref)
        lids.append(lid)
    tmp_db.deposit(b1, 50.0)
    tmp_db.record_repayment(lids[0], b1, 1000.0, 10.0, is_prepayment=True)
    tmp_db.mark_defaulted(lids[1], b2)
    assert tmp_db.get_user(b1)["trust_score"] == 665
    assert tmp_db.get_user(b2)["trust_score"] == 600
    assert len(pd.read_csv(tmp_db.history_path)) == 2

def test_reconcile_empty_repayments_and_emi(tmp_path):
    assert calc_emi(1200.0, 0.0, 12) == 100.0
    with pytest.raises(InsufficientLiquidityError):
        AuctionEngine().match_bids(BorrowerListing(1, 1, 1000.0, 0.12, 12), [InvestorBid(1, 1, 2, 400.0, 0.10)], require_full=True)
    _, _, partial_ref = AuctionEngine().match_bids(BorrowerListing(1, 1, 20.0, 0.12, 12), [InvestorBid(1, 1, 2, 33.33, 0.10)])
    assert partial_ref == [(2, 13.46)]
    tables = {
        "listings": [{"listing_id": 1, "apr": 0.12, "status": "ACTIVE"}],
        "notes": [{"note_id": 1, "listing_id": 1, "investor_id": 2, "principal": 1000.0, "share": 1.0, "status": "ACTIVE"}],
        "repayments": [],
    }
    export_auction_files(tables, str(tmp_path))
    rec, piv = reconcile_payouts(*load_auction_files(str(tmp_path)))
    assert rec["reconciled"].all()
    assert not piv.empty

def test_irr_engines_and_storage(tmp_path):
    principals = np.array([10000.0, 20000.0])
    aprs = np.array([0.12, 0.0])
    terms = np.array([12, 12], dtype=np.int64)
    loan_cf, _ = build_waterfall_cashflows(principals, aprs, terms, np.ones((2, 12)), np.array([[0.5, 0.5], [0.5, 0.5]]))
    cf_matrix = np.hstack([(-principals)[:, None], loan_cf])
    irr_s = portfolio_irr_serial(cf_matrix)
    irr_p = portfolio_irr_parallel(cf_matrix)
    irr_g = irr_gu(cf_matrix)
    assert np.allclose(irr_s, irr_p, atol=1e-6)
    assert np.allclose(irr_s, irr_g, atol=1e-6)
    assert contract_irr(principals[0], loan_cf[0, 0], 12) == pytest.approx(0.12, abs=1e-6)
    mm_irr = memmap_portfolio_irr(cf_matrix, str(tmp_path / "pay.dat"))
    meta = np.zeros(2, dtype=LOAN_DTYPE)
    meta["loan_id"] = [1, 2]
    meta["principal"] = principals
    loaded_meta, loaded_irr = store_portfolio_hdf5(meta, cf_matrix, mm_irr, str(tmp_path / "p.h5"))
    assert len(loaded_meta) == 2
    assert np.allclose(loaded_irr, mm_irr, atol=1e-6)

def test_clean_lendingclub_maturity():
    base = {"term": " 60 months", "int_rate": "10.0%", "emp_length": None, "annual_inc": 80000, "dti": 12.0, "fico_range_low": 700, "purpose": "credit_card"}
    raw = pd.DataFrame([
        {**base, "loan_amnt": 10000, "loan_status": "Fully Paid", "issue_d": "Jan-2013", "last_pymnt_d": "Jun-2018", "total_pymnt": 12200.0},
        {**base, "loan_amnt": 10000, "loan_status": "Fully Paid", "issue_d": "Jan-2018", "last_pymnt_d": "Dec-2018", "total_pymnt": 10500.0},
    ])
    cleaned, _ = clean_lendingclub(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["purpose"] == "debt_consolidation"

def test_spark_etl(tmp_path):
    pytest.importorskip("pyspark")
    from lendwise_etl.pipeline import create_spark_session, run_spark_pipeline
    try:
        s = create_spark_session("Test")
        s.stop()
    except Exception as e:
        pytest.skip(f"Java JDK unavailable: {e}")
    df = pd.DataFrame([{"loan_id": 1, "loan_amount": 10000.0, "apr": 0.12, "term_months": 12, "purpose": "home", "emp_length": 5, "annual_income": 500000.0, "dti": 15.0, "credit_score": 730, "outcome": 0, "event_time": 12, "projected_yield": 0.066, "realized_yield": 0.066}])
    csv_in, pq_out = str(tmp_path / "in.csv"), str(tmp_path / "out.parquet")
    df.to_csv(csv_in, index=False)
    res = run_spark_pipeline(csv_in, pq_out, explain_plan=False)
    assert res["audit"]["passed"]
    assert "udf_expected_yield" in pd.read_parquet(pq_out).columns

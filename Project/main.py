import math
import os
import time
import numpy as np
import pandas as pd
from db import BASE_DIR, Database
from marketplace import (
    COMMISSION_RATE, PURPOSES, AuctionEngine, BorrowerListing,
    HighestAmountStrategy, InsufficientLiquidityError, InvestorBid,
    LowestAPRStrategy, calc_emi, export_auction_files, load_auction_files,
    reconcile_payouts,
)
from modeling_and_plots import train_classifier
from yield_engine import (
    LOAN_DTYPE, build_waterfall_cashflows, contract_irr, irr_gu,
    memmap_portfolio_irr, portfolio_irr_parallel, portfolio_irr_serial,
    store_portfolio_hdf5, ufunc_stride_stats,
)

MODEL_PATH = os.path.join(BASE_DIR, "data", "models", "outcome_classifier.joblib")

def read_num(prompt, allow_zero=False, as_int=False):
    while True:
        try:
            v = int(input(prompt)) if as_int else float(input(prompt))
        except ValueError:
            print("enter a number")
            continue
        if math.isfinite(v) and (v > 0 or (allow_zero and v == 0)):
            return v
        print("enter a finite positive number")

def _load_model():
    if not os.path.exists(MODEL_PATH):
        print("training outcome classifier for first run...")
        try:
            return train_classifier(data_dir=os.path.dirname(os.path.dirname(MODEL_PATH)), quiet=True)
        except Exception as e:
            print("model training failed:", e)
            return None
    try:
        import joblib
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print("model not loaded:", e)
        return None

def run_portfolio_demo():
    rng = np.random.default_rng(42)
    n_loans, n_months, n_inv = 1500, 36, 4
    principals = rng.uniform(5000, 50000, size=n_loans)
    aprs = rng.uniform(0.08, 0.22, size=n_loans)
    terms = np.full(n_loans, n_months, dtype=np.int64)
    surv = rng.uniform(0.985, 1.0, size=(n_loans, n_months))
    weights = rng.dirichlet(np.ones(n_inv), size=n_loans)
    loan_cf, waterfalls = build_waterfall_cashflows(principals, aprs, terms, surv, weights)
    info = ufunc_stride_stats(loan_cf, weights)
    cf_matrix = np.hstack([(-principals)[:, None], loan_cf])
    r = aprs / 12.0
    emis = principals * (r * (1 + r) ** terms) / ((1 + r) ** terms - 1)
    portfolio_irr_serial(cf_matrix[:5])
    portfolio_irr_parallel(cf_matrix[:5])
    t0 = time.perf_counter()
    irr_s = portfolio_irr_serial(cf_matrix)
    t_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    irr_p = portfolio_irr_parallel(cf_matrix)
    t_p = time.perf_counter() - t1
    t2 = time.perf_counter()
    irr_c = contract_irr(principals, emis, terms)
    t_c = time.perf_counter() - t2
    irr_g = irr_gu(cf_matrix)
    memmap_irr = memmap_portfolio_irr(cf_matrix)
    meta = np.zeros(n_loans, dtype=LOAN_DTYPE)
    meta["loan_id"] = np.arange(1, n_loans + 1)
    meta["principal"] = principals
    meta["apr"] = aprs
    meta["term"] = terms
    loaded_meta, loaded_irr = store_portfolio_hdf5(meta, cf_matrix, memmap_irr)
    print(f"Waterfall shape: {waterfalls.shape} | Stride view shares memory: {info['shares_memory']}")
    print(f"IRR timings (1500 loans) -> serial: {t_s:.4f}s | parallel: {t_p:.4f}s | @vectorize: {t_c:.4f}s")
    print(f"Max diff serial vs parallel: {np.nanmax(np.abs(irr_s - irr_p)):.2e} | guvectorize diff: {np.nanmax(np.abs(irr_p - irr_g)):.2e}")
    print(f"Memmap & HDF5 verified: {len(loaded_meta)} records, mean IRR={np.nanmean(loaded_irr)*100:.2f}%, contract mean={np.nanmean(irr_c)*100:.2f}%")

def _user_session(db, user):
    uid = user["user_id"]
    while True:
        fresh = db.get_user(uid)
        print(f"\n--- LENDWISE ({fresh['name']} | Balance: {fresh['balance']:.2f} | Score: {fresh['trust_score']}) ---")
        print("1. Wallet (Deposit/Withdraw)  2. Create Listing  3. Match My Listings")
        print("4. Browse & Invest            5. My Notes        6. Repay/Prepay/Default")
        print("7. Export & Reconcile         8. Logout")
        ch = input("enter choice: ").strip()
        if ch == "1":
            print("1. Deposit  2. Withdraw")
            sub = input("enter choice: ").strip()
            if sub not in ("1", "2"):
                print("invalid choice")
                continue
            try:
                amt = read_num("enter amount: ")
                bal = db.deposit(uid, amt) if sub == "1" else db.withdraw(uid, amt)
                print(f"updated balance: {bal:.2f}")
            except ValueError as e:
                print(e)
        elif ch == "2":
            amount = read_num("loan amount: ")
            apr_pct = read_num("APR (%): ")
            term = read_num("tenure months (1-120): ", as_int=True)
            purpose = input(f"purpose ({'/'.join(PURPOSES)}): ").strip().lower()
            if purpose not in PURPOSES:
                purpose = "personal"
            emp_len = read_num("employment years: ", allow_zero=True, as_int=True)
            income = read_num("annual income: ")
            dti = read_num("DTI (%): ", allow_zero=True)
            try:
                lid = db.create_listing(uid, amount, apr_pct / 100.0, term, purpose, emp_len, dti, income)
                print(f"listing created: {lid}")
            except ValueError as e:
                print(e)
        elif ch == "3":
            listings = db.get_user_listings(uid)
            if not listings:
                print("no listings yet")
                continue
            for item in listings:
                print(f"id:{item['listing_id']} target:{item['amount']:.2f} funded:{item['funded_amount']:.2f} apr:{item['apr']*100:.1f}% status:{item['status']}")
            lid = read_num("listing id to match: ", as_int=True)
            row = db.get_listing(lid)
            if not row or row["borrower_id"] != uid:
                print("not your listing")
                continue
            bids_raw = [b for b in db.get_listing_bids(lid) if b["status"] == "PENDING"]
            if not bids_raw:
                print("no pending bids for that listing")
                continue
            listing = BorrowerListing(row["listing_id"], row["borrower_id"], row["amount"], row["apr"], row["term_months"], row["purpose"], row["funded_amount"])
            bids = [InvestorBid(b["bid_id"], b["listing_id"], b["investor_id"], b["amount"], b["min_apr"]) for b in bids_raw]
            if input("strategy (1=lowest APR, 2=highest bid): ").strip() == "2":
                strat = HighestAmountStrategy()
                print("using HighestAmountStrategy")
            else:
                strat = LowestAPRStrategy()
                print("using LowestAPRStrategy")
            req_full = input("require full funding? (y/n): ").strip().lower() == "y"
            try:
                notes, updates, refunds = AuctionEngine(strat).match_bids(listing, bids, require_full=req_full)
                db.save_auction_result(lid, notes, updates, refunds)
                print(f"matched {len(notes)} note(s)")
            except InsufficientLiquidityError as e:
                print("liquidity error:", e)
        elif ch == "4":
            listings = db.get_open_listings()
            if not listings:
                print("no open listings")
                continue
            model = _load_model()
            for item in listings:
                rem = round(item["amount"] - item["funded_amount"], 2)
                risk = ""
                if model is not None:
                    row_data = {
                        "loan_amount": item["amount"], "apr": item["apr"], "term_months": item["term_months"],
                        "purpose": item["purpose"], "emp_length": item["emp_length"], "annual_income": item["annual_income"],
                        "dti": item["dti"], "credit_score": item["credit_score"],
                    }
                    pm = dict(zip(model.classes_, model.predict_proba(pd.DataFrame([row_data]))[0]))
                    risk = f" | P(repaid/def/pre): {pm.get(0,0):.0%}/{pm.get(1,0):.0%}/{pm.get(2,0):.0%}"
                print(f"id:{item['listing_id']} {item['borrower_name']}(score:{item['trust_score']}) rem:{rem:.2f} apr:{item['apr']*100:.1f}% {item['term_months']}m {item['purpose']}{risk}")
            lid = read_num("listing id: ", as_int=True)
            amt = read_num("investment principal: ")
            min_apr = read_num("min acceptable APR (%): ", allow_zero=True)
            fee = round(amt * COMMISSION_RATE, 2)
            print(f"Principal: {amt:.2f} | Commission (1%): {fee:.2f} | Total Debit: {amt + fee:.2f}")
            if input("confirm? (y/n): ").strip().lower() == "y":
                try:
                    bid_id, fee, debit = db.place_bid(lid, uid, amt, min_apr / 100.0)
                    print(f"bid {bid_id} placed, debited {debit:.2f}")
                except ValueError as e:
                    print(e)
        elif ch == "5":
            notes = db.get_user_notes(uid)
            for n in notes:
                print(f"note:{n['note_id']} listing:{n['listing_id']} amt:{n['principal']:.2f} share:{n['share']*100:.1f}% status:{n['status']}")
            if not notes:
                print("no fractional notes")
        elif ch == "6":
            active = [item for item in db.get_user_listings(uid) if item["status"] == "ACTIVE" and item["funded_amount"] > 0]
            if not active:
                print("no active loans to repay")
                continue
            for item in active:
                rem = round(item["funded_amount"] - db.get_paid_principal(item["listing_id"]), 2)
                print(f"id:{item['listing_id']} funded:{item['funded_amount']:.2f} remaining:{rem:.2f}")
            lid = read_num("listing id: ", as_int=True)
            row = db.get_listing(lid)
            if not row or row["borrower_id"] != uid or row["status"] != "ACTIVE":
                print("not your active listing")
                continue
            rem = round(max(0.0, row["funded_amount"] - db.get_paid_principal(lid)), 2)
            interest = round(rem * (row["apr"] / 12.0), 2)
            print("1. Monthly EMI  2. Partial Prepay  3. Full Prepay  4. Mark Defaulted")
            sub = input("enter choice: ").strip()
            try:
                if sub == "4":
                    db.mark_defaulted(lid, uid)
                    print("marked defaulted")
                elif sub in ("1", "2", "3"):
                    if sub == "1":
                        p_amt = min(rem, max(0.0, calc_emi(row["funded_amount"], row["apr"], row["term_months"]) - interest))
                        prepay = False
                    elif sub == "2":
                        p_amt = min(rem, read_num(f"principal (max {rem:.2f}): "))
                        prepay = True
                    else:
                        p_amt = rem
                        prepay = True
                    db.record_repayment(lid, uid, round(p_amt, 2), interest, is_prepayment=prepay)
                    print(f"paid principal {p_amt:.2f} + interest {interest:.2f}")
            except ValueError as e:
                print(e)
        elif ch == "7":
            export_auction_files(db.export_tables_dict())
            rec, piv = reconcile_payouts(*load_auction_files())
            if rec.empty:
                print("no notes to reconcile")
            else:
                print(rec[["note_id", "listing_id", "principal", "paid_principal", "outstanding_principal", "reconciled"]])
                print(piv)
        elif ch == "8":
            break
        else:
            print("invalid choice")

def main():
    db = Database()
    try:
        while True:
            print("\n=== LENDWISE P2P MARKETPLACE ===")
            print("1. Register  2. Login  3. Portfolio & IRR Benchmark  4. Exit")
            ch = input("enter choice: ").strip()
            if ch == "1":
                name = input("name: ").strip()
                uname = input("username: ").strip()
                pw = input("password: ").strip()
                uid = db.register_user(name, uname, pw) if name and uname and pw else None
                print(f"registered id {uid}" if uid else "invalid or duplicate username")
            elif ch == "2":
                user = db.login_user(input("username: ").strip(), input("password: ").strip())
                if user:
                    _user_session(db, user)
                else:
                    print("invalid credentials")
            elif ch == "3":
                run_portfolio_demo()
            elif ch == "4":
                break
    except (KeyboardInterrupt, EOFError):
        print("\nexiting")
    finally:
        db.close()

if __name__ == "__main__":
    main()

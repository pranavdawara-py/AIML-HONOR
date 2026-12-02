import json
import os
from abc import ABC, abstractmethod
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXPORT_DIR = os.path.join(BASE_DIR, "data", "exports")
COMMISSION_RATE = 0.01  # keeping simple for now, flat 1% investor fee without a separate ledger
PURPOSES = ("debt_consolidation", "business", "education", "home", "personal")

def calc_emi(principal, apr, term_months):
    if term_months <= 0:
        raise ValueError("Tenure must be at least 1 month")
    r = apr / 12.0
    if r == 0:
        return round(principal / term_months, 2)
    factor = (1 + r) ** term_months
    return round(principal * (r * factor) / (factor - 1), 2)

def projected_yield(apr, term_months):
    if apr <= 0:
        return 0.0
    total_paid = calc_emi(10000.0, apr, term_months) * term_months
    return round(((total_paid - 10000.0) / 10000.0) * (12.0 / term_months), 5)

class InsufficientLiquidityError(Exception):
    pass

class BorrowerListing:
    def __init__(self, listing_id, borrower_id, amount, apr, term_months, purpose="personal", funded_amount=0.0):
        if amount <= 0 or apr < 0 or term_months <= 0:
            raise ValueError("Invalid listing terms")
        self.listing_id = listing_id
        self.borrower_id = borrower_id
        self.amount = float(amount)
        self.apr = float(apr)
        self.term_months = int(term_months)
        self.purpose = purpose
        self.funded_amount = float(funded_amount)
    @property
    def remaining_amount(self):
        return round(max(0.0, self.amount - self.funded_amount), 2)

class InvestorBid:
    def __init__(self, bid_id, listing_id, investor_id, amount, min_apr):
        if amount <= 0 or min_apr < 0:
            raise ValueError("Invalid bid terms")
        self.bid_id = bid_id
        self.listing_id = listing_id
        self.investor_id = investor_id
        self.amount = float(amount)
        self.min_apr = float(min_apr)

class FractionalNote:
    def __init__(self, listing_id, investor_id, principal, share, apr):
        self.listing_id = listing_id
        self.investor_id = investor_id
        self.principal = round(float(principal), 2)
        self.share = round(float(share), 6)
        self.apr = float(apr)
    def monthly_emi(self, term_months):
        return calc_emi(self.principal, self.apr, term_months)

class NoteFactory:
    @staticmethod
    def create_note(listing, investor_id, allocated_principal):
        if allocated_principal <= 0:
            raise ValueError("Allocated principal must be positive")
        return FractionalNote(listing.listing_id, investor_id, allocated_principal, allocated_principal / listing.amount, listing.apr)

class AllocationStrategy(ABC):
    @abstractmethod
    def prioritize(self, listing, bids):
        pass

class LowestAPRStrategy(AllocationStrategy):
    def prioritize(self, listing, bids):
        eligible = [b for b in bids if b.min_apr <= listing.apr and b.investor_id != listing.borrower_id]
        return sorted(eligible, key=lambda b: (b.min_apr, b.bid_id))

class HighestAmountStrategy(AllocationStrategy):
    def prioritize(self, listing, bids):
        eligible = [b for b in bids if b.min_apr <= listing.apr and b.investor_id != listing.borrower_id]
        return sorted(eligible, key=lambda b: (-b.amount, b.min_apr, b.bid_id))

def _refund_with_fee(amount):
    return round(amount + round(amount * COMMISSION_RATE, 2), 2)

class AuctionEngine:
    def __init__(self, strategy=None):
        self.strategy = strategy or LowestAPRStrategy()
    def match_bids(self, listing, bids, require_full=False):
        ordered = self.strategy.prioritize(listing, bids)
        eligible_ids = {b.bid_id for b in ordered}
        remaining = listing.remaining_amount
        if require_full and sum(b.amount for b in ordered) < remaining:
            raise InsufficientLiquidityError(f"Listing {listing.listing_id} needs {remaining:.2f}")
        notes, bid_updates, refunds = [], [], []
        for bid in ordered:
            if remaining <= 0:
                bid_updates.append((bid.bid_id, "REJECTED"))
                refunds.append((bid.investor_id, _refund_with_fee(bid.amount)))
                continue
            alloc = round(min(bid.amount, remaining), 2)
            notes.append(NoteFactory.create_note(listing, bid.investor_id, alloc))
            remaining = round(remaining - alloc, 2)
            if alloc < bid.amount:
                bid_updates.append((bid.bid_id, "PARTIALLY_ACCEPTED"))
                refunds.append((bid.investor_id, _refund_with_fee(round(bid.amount - alloc, 2))))
            else:
                bid_updates.append((bid.bid_id, "ACCEPTED"))
        for bid in bids:
            if bid.bid_id not in eligible_ids:
                bid_updates.append((bid.bid_id, "REJECTED"))
                refunds.append((bid.investor_id, _refund_with_fee(bid.amount)))
        return notes, bid_updates, refunds

def export_auction_files(tables_dict, out_dir=DEFAULT_EXPORT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "listings.json"), "w", encoding="utf-8") as f:
        json.dump(tables_dict["listings"], f, indent=2)
    pd.DataFrame(tables_dict["notes"], columns=["note_id", "listing_id", "investor_id", "principal", "share", "status"]).to_csv(os.path.join(out_dir, "notes.csv"), index=False)
    pd.DataFrame(tables_dict["repayments"], columns=["repayment_id", "listing_id", "investor_id", "principal_paid", "interest_paid", "is_prepayment"]).to_csv(os.path.join(out_dir, "repayments.csv"), index=False)

def load_auction_files(out_dir=DEFAULT_EXPORT_DIR):
    with open(os.path.join(out_dir, "listings.json"), "r", encoding="utf-8") as f:
        listings_df = pd.DataFrame(json.load(f))
    return listings_df, pd.read_csv(os.path.join(out_dir, "notes.csv")), pd.read_csv(os.path.join(out_dir, "repayments.csv"))

def add_reconciled_flag(df):
    df["outstanding_principal"] = (df["principal"] - df["paid_principal"]).round(2)
    df["reconciled"] = (df["outstanding_principal"] >= -0.05) & (df["paid_principal"] <= df["principal"] + 0.05)
    return df

def reconcile_payouts(listings_df, notes_df, repayments_df):
    if notes_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    if repayments_df.empty:
        repay_agg = pd.DataFrame(columns=["listing_id", "investor_id", "paid_principal", "paid_interest", "prepayment_count"])
    else:
        repay_agg = repayments_df.groupby(["listing_id", "investor_id"], as_index=False).agg(
            paid_principal=("principal_paid", "sum"),
            paid_interest=("interest_paid", "sum"),
            prepayment_count=("is_prepayment", "sum"),
        )
    repay_agg = repay_agg.astype({"listing_id": int, "investor_id": int, "paid_principal": float, "paid_interest": float, "prepayment_count": int})
    reconciled_df = (
        notes_df.merge(listings_df[["listing_id", "apr", "status"]], on="listing_id", how="left", suffixes=("", "_loan"))
        .merge(repay_agg, on=["listing_id", "investor_id"], how="left")
        .fillna({"paid_principal": 0.0, "paid_interest": 0.0, "prepayment_count": 0})
        .assign(total_received=lambda d: (d["paid_principal"] + d["paid_interest"]).round(2))
        .pipe(add_reconciled_flag)
    )
    summary_pivot = pd.pivot_table(
        reconciled_df, index="status_loan",
        values=["principal", "paid_principal", "paid_interest", "outstanding_principal"],
        aggfunc="sum", fill_value=0.0
    ).round(2)
    return reconciled_df, summary_pivot

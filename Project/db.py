import csv
import hashlib
import os
import sqlite3
from marketplace import COMMISSION_RATE, projected_yield

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "lendwise.db")  # one local sqlite file for now; full product would use a hosted db
HISTORY_FIELDS = [
    "loan_id", "loan_amount", "apr", "term_months", "purpose", "emp_length",
    "annual_income", "dti", "credit_score", "outcome", "event_time",
    "projected_yield", "realized_yield",
]

def _valid_amt(amount):
    amt = round(float(amount), 2)
    if not 0.01 <= amt <= 1e9:
        raise ValueError("amount must be between 0.01 and 1e9")
    return amt

class Database:
    def __init__(self, db_path=DB_PATH, history_path=None):
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.history_path = history_path or os.path.join(parent or BASE_DIR, "history.csv")
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_tables()
    def _init_tables(self):
        with self.conn:
            self.conn.execute("""CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                balance REAL NOT NULL DEFAULT 0.0,
                trust_score INTEGER NOT NULL DEFAULT 650
            )""")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS listings (
                listing_id INTEGER PRIMARY KEY AUTOINCREMENT,
                borrower_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                funded_amount REAL NOT NULL DEFAULT 0.0,
                apr REAL NOT NULL,
                term_months INTEGER NOT NULL,
                purpose TEXT NOT NULL,
                emp_length INTEGER NOT NULL,
                annual_income REAL NOT NULL DEFAULT 0.0,
                dti REAL NOT NULL,
                credit_score INTEGER NOT NULL DEFAULT 650,
                status TEXT NOT NULL DEFAULT 'OPEN',
                FOREIGN KEY (borrower_id) REFERENCES users(user_id)
            )""")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS bids (
                bid_id INTEGER PRIMARY KEY AUTOINCREMENT,
                listing_id INTEGER NOT NULL,
                investor_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                min_apr REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                FOREIGN KEY (listing_id) REFERENCES listings(listing_id),
                FOREIGN KEY (investor_id) REFERENCES users(user_id)
            )""")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS fractional_notes (
                note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                listing_id INTEGER NOT NULL,
                investor_id INTEGER NOT NULL,
                principal REAL NOT NULL,
                share REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                FOREIGN KEY (listing_id) REFERENCES listings(listing_id),
                FOREIGN KEY (investor_id) REFERENCES users(user_id)
            )""")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS repayments (
                repayment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                listing_id INTEGER NOT NULL,
                investor_id INTEGER NOT NULL,
                principal_paid REAL NOT NULL,
                interest_paid REAL NOT NULL,
                is_prepayment INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (listing_id) REFERENCES listings(listing_id),
                FOREIGN KEY (investor_id) REFERENCES users(user_id)
            )""")
    def _hash_pw(self, password, salt=None):
        salt = salt or os.urandom(8).hex()
        return salt + "$" + hashlib.sha256((salt + password).encode()).hexdigest()
    def register_user(self, name, username, password):
        try:
            with self.conn:
                cur = self.conn.execute(
                    "INSERT INTO users (name, username, password_hash, balance, trust_score) VALUES (?, ?, ?, 0.0, 650)",
                    (name, username, self._hash_pw(password))
                )
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None
    def login_user(self, username, password):
        row = self.conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return None
        salt, _ = row["password_hash"].split("$", 1)
        if self._hash_pw(password, salt) == row["password_hash"]:
            data = dict(row)
            data.pop("password_hash", None)
            return data
        return None
    def get_user(self, user_id):
        row = self.conn.execute(
            "SELECT user_id, name, username, balance, trust_score FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        return dict(row) if row else None
    def _update_score(self, user_id, delta):
        user = self.get_user(user_id)
        if user:
            score = max(300, min(850, int(user["trust_score"]) + delta))
            self.conn.execute("UPDATE users SET trust_score = ? WHERE user_id = ?", (score, user_id))
    def deposit(self, user_id, amount):
        amt = _valid_amt(amount)
        with self.conn:
            self.conn.execute("UPDATE users SET balance = round(balance + ?, 2) WHERE user_id = ?", (amt, user_id))
        return self.get_user(user_id)["balance"]
    def withdraw(self, user_id, amount):
        amt = _valid_amt(amount)
        user = self.get_user(user_id)
        if not user or user["balance"] < amt:
            raise ValueError("Insufficient balance")
        with self.conn:
            self.conn.execute("UPDATE users SET balance = round(balance - ?, 2) WHERE user_id = ?", (amt, user_id))
        return self.get_user(user_id)["balance"]
    def create_listing(self, borrower_id, amount, apr, term_months, purpose, emp_length, dti, annual_income=400000.0):
        amt = _valid_amt(amount)
        if not 0 < apr <= 1.0 or not 1 <= term_months <= 120:
            raise ValueError("Invalid APR or tenure")
        inc = _valid_amt(annual_income)
        if emp_length < 0 or dti < 0:
            raise ValueError("Employment length and DTI cannot be negative")
        user = self.get_user(borrower_id)
        if user:
            score = int(user["trust_score"])
        else:
            score = 650  # starting at 650 for now without bureau data; repay/default moves it
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO listings (borrower_id, amount, apr, term_months, purpose, emp_length, annual_income, dti, credit_score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (borrower_id, amt, round(apr, 4), int(term_months), purpose, int(emp_length), inc, round(dti, 2), score)
            )
        return cur.lastrowid
    def get_listing(self, listing_id):
        row = self.conn.execute("SELECT * FROM listings WHERE listing_id = ?", (listing_id,)).fetchone()
        return dict(row) if row else None
    def get_open_listings(self):
        rows = self.conn.execute(
            """SELECT l.*, u.username AS borrower_name, u.trust_score FROM listings l
               JOIN users u ON l.borrower_id = u.user_id
               WHERE l.status IN ('OPEN', 'PARTIALLY_FUNDED')"""
        ).fetchall()
        return [dict(r) for r in rows]
    def get_user_listings(self, borrower_id):
        rows = self.conn.execute("SELECT * FROM listings WHERE borrower_id = ?", (borrower_id,)).fetchall()
        return [dict(r) for r in rows]
    def place_bid(self, listing_id, investor_id, amount, min_apr):
        listing = self.get_listing(listing_id)
        if not listing or listing["status"] not in ("OPEN", "PARTIALLY_FUNDED"):
            raise ValueError("Listing is not open")
        if listing["borrower_id"] == investor_id:
            raise ValueError("Cannot invest in your own listing")
        amt = _valid_amt(amount)
        if min_apr < 0 or min_apr > listing["apr"]:
            raise ValueError("Invalid minimum APR")
        remaining = round(listing["amount"] - listing["funded_amount"], 2)
        if amt > remaining:
            raise ValueError(f"Amount exceeds remaining target ({remaining})")
        commission = round(amt * COMMISSION_RATE, 2)
        total_debit = round(amt + commission, 2)
        investor = self.get_user(investor_id)
        if not investor or investor["balance"] < total_debit:
            raise ValueError(f"Insufficient balance (need {total_debit:.2f} with 1% commission)")
        with self.conn:
            self.conn.execute("UPDATE users SET balance = round(balance - ?, 2) WHERE user_id = ?", (total_debit, investor_id))
            cur = self.conn.execute(
                "INSERT INTO bids (listing_id, investor_id, amount, min_apr, status) VALUES (?, ?, ?, ?, 'PENDING')",
                (listing_id, investor_id, amt, round(min_apr, 4))
            )
        return cur.lastrowid, commission, total_debit
    def get_listing_bids(self, listing_id):
        rows = self.conn.execute("SELECT * FROM bids WHERE listing_id = ?", (listing_id,)).fetchall()
        return [dict(r) for r in rows]
    def save_auction_result(self, listing_id, notes, bid_updates, refunds):
        listing = self.get_listing(listing_id)
        total_new = round(sum(n.principal for n in notes), 2)
        new_funded = round(listing["funded_amount"] + total_new, 2)
        if new_funded >= listing["amount"]:
            new_status = "ACTIVE"
        elif new_funded > 0:
            new_status = "PARTIALLY_FUNDED"
        else:
            new_status = "OPEN"
        with self.conn:
            for bid_id, status in bid_updates:
                self.conn.execute("UPDATE bids SET status = ? WHERE bid_id = ?", (status, bid_id))
            for investor_id, refund_amt in refunds:
                if refund_amt > 0:
                    self.conn.execute("UPDATE users SET balance = round(balance + ?, 2) WHERE user_id = ?", (round(refund_amt, 2), investor_id))
            for note in notes:
                self.conn.execute(
                    "INSERT INTO fractional_notes (listing_id, investor_id, principal, share, status) VALUES (?, ?, ?, ?, 'ACTIVE')",
                    (note.listing_id, note.investor_id, note.principal, note.share)
                )
            if total_new > 0:
                self.conn.execute("UPDATE users SET balance = round(balance + ?, 2) WHERE user_id = ?", (total_new, listing["borrower_id"]))
            self.conn.execute("UPDATE listings SET funded_amount = ?, status = ? WHERE listing_id = ?", (new_funded, new_status, listing_id))
    def get_user_notes(self, investor_id):
        rows = self.conn.execute(
            """SELECT fn.*, l.apr, l.term_months, l.purpose, l.status AS loan_status
               FROM fractional_notes fn JOIN listings l ON fn.listing_id = l.listing_id
               WHERE fn.investor_id = ?""",
            (investor_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    def get_listing_notes(self, listing_id):
        rows = self.conn.execute("SELECT * FROM fractional_notes WHERE listing_id = ?", (listing_id,)).fetchall()
        return [dict(r) for r in rows]
    def get_paid_principal(self, listing_id):
        row = self.conn.execute("SELECT COALESCE(SUM(principal_paid), 0.0) AS total_p FROM repayments WHERE listing_id = ?", (listing_id,)).fetchone()
        return round(row["total_p"], 2)
    def _append_history(self, listing_id, outcome_code):
        listing = self.get_listing(listing_id)
        if not listing or listing["funded_amount"] <= 0:
            return
        agg = self.conn.execute(
            "SELECT COALESCE(SUM(principal_paid), 0.0) AS total_p, COALESCE(SUM(interest_paid), 0.0) AS total_i, COUNT(*) AS pay_cnt FROM repayments WHERE listing_id = ?",
            (listing_id,)
        ).fetchone()
        funded = listing["funded_amount"]
        note_cnt = max(1, len(self.get_listing_notes(listing_id)))
        est_months = max(1, round(agg["pay_cnt"] / note_cnt))
        event_time = listing["term_months"] if outcome_code == 0 else min(listing["term_months"], est_months)
        proj_yield = projected_yield(listing["apr"], listing["term_months"])
        if outcome_code == 1:
            realized_yield = round(((agg["total_p"] + agg["total_i"]) - funded) / funded, 5)
        else:
            realized_yield = round((agg["total_i"] / funded) * (12.0 / max(1, event_time)), 5)
        parent = os.path.dirname(self.history_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        write_header = not os.path.exists(self.history_path) or os.path.getsize(self.history_path) == 0
        with open(self.history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "loan_id": listing["listing_id"], "loan_amount": funded, "apr": listing["apr"],
                "term_months": listing["term_months"], "purpose": listing["purpose"],
                "emp_length": listing["emp_length"], "annual_income": listing["annual_income"],
                "dti": listing["dti"], "credit_score": listing["credit_score"],
                "outcome": outcome_code, "event_time": event_time,
                "projected_yield": proj_yield, "realized_yield": realized_yield,
            })
    def record_repayment(self, listing_id, borrower_id, principal_amt, interest_amt, is_prepayment=False):
        listing = self.get_listing(listing_id)
        if not listing or listing["borrower_id"] != borrower_id or listing["status"] != "ACTIVE":
            raise ValueError("Loan is not active for repayment")
        if principal_amt < 0 or interest_amt < 0 or (principal_amt + interest_amt) <= 0:
            raise ValueError("Payment amounts must be valid and greater than zero")
        still_owed = round(listing["funded_amount"] - self.get_paid_principal(listing_id), 2)
        if principal_amt > still_owed + 0.05:
            raise ValueError(f"Principal exceeds remaining {still_owed:.2f} owed")
        total_payment = round(principal_amt + interest_amt, 2)
        borrower = self.get_user(borrower_id)
        if not borrower or borrower["balance"] < total_payment:
            raise ValueError(f"Insufficient balance to pay {total_payment:.2f}")
        notes = self.get_listing_notes(listing_id)
        if not notes:
            raise ValueError("No fractional notes found for listing")
        total_note_principal = sum(n["principal"] for n in notes)
        p_left, i_left = principal_amt, interest_amt
        with self.conn:
            self.conn.execute("UPDATE users SET balance = round(balance - ?, 2) WHERE user_id = ?", (total_payment, borrower_id))
            for i, note in enumerate(notes):
                if i == len(notes) - 1:
                    p_share, i_share = round(p_left, 2), round(i_left, 2)
                else:
                    ratio = note["principal"] / total_note_principal
                    p_share, i_share = round(principal_amt * ratio, 2), round(interest_amt * ratio, 2)
                p_left -= p_share
                i_left -= i_share
                self.conn.execute(
                    "INSERT INTO repayments (listing_id, investor_id, principal_paid, interest_paid, is_prepayment) VALUES (?, ?, ?, ?, ?)",
                    (listing_id, note["investor_id"], p_share, i_share, int(is_prepayment))
                )
                self.conn.execute(
                    "UPDATE users SET balance = round(balance + ?, 2) WHERE user_id = ?",
                    (round(p_share + i_share, 2), note["investor_id"])
                )
            if self.get_paid_principal(listing_id) >= listing["funded_amount"] - 0.05:
                final_status = "PREPAID" if is_prepayment else "REPAID"
                self.conn.execute("UPDATE listings SET status = ? WHERE listing_id = ?", (final_status, listing_id))
                self.conn.execute("UPDATE fractional_notes SET status = ? WHERE listing_id = ?", (final_status, listing_id))
                self._update_score(borrower_id, 15)
                self._append_history(listing_id, 2 if is_prepayment else 0)
    def mark_defaulted(self, listing_id, borrower_id):
        listing = self.get_listing(listing_id)
        if not listing or listing["borrower_id"] != borrower_id or listing["status"] != "ACTIVE":
            raise ValueError("Loan cannot be marked defaulted")
        with self.conn:
            self.conn.execute("UPDATE listings SET status = 'DEFAULTED' WHERE listing_id = ?", (listing_id,))
            self.conn.execute("UPDATE fractional_notes SET status = 'DEFAULTED' WHERE listing_id = ?", (listing_id,))
            self._update_score(borrower_id, -50)  # self-reported default for now; real platform tracks missed EMIs
            self._append_history(listing_id, 1)
    def export_tables_dict(self):
        return {
            "listings": [dict(r) for r in self.conn.execute("SELECT * FROM listings").fetchall()],
            "bids": [dict(r) for r in self.conn.execute("SELECT * FROM bids").fetchall()],
            "notes": [dict(r) for r in self.conn.execute("SELECT * FROM fractional_notes").fetchall()],
            "repayments": [dict(r) for r in self.conn.execute("SELECT * FROM repayments").fetchall()],
        }
    def close(self):
        self.conn.close()

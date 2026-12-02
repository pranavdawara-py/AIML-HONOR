import os
import h5py
import numpy as np
from numba import guvectorize, njit, prange, vectorize

LOAN_DTYPE = np.dtype([
    ("loan_id", "i4"), ("principal", "f8"), ("apr", "f8"), ("term", "i4"), ("outcome", "i4")
])
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MEMMAP_PATH = os.path.join(BASE_DIR, "data", "payments.dat")
DEFAULT_HDF5_PATH = os.path.join(BASE_DIR, "data", "portfolio.h5")

def build_waterfall_cashflows(principals, aprs, terms, survival_rates, investor_weights):
    n_loans, n_months = survival_rates.shape
    r = np.where(aprs > 0, aprs / 12.0, 1e-9)[:, None]
    factor = (1.0 + r) ** terms[:, None]
    emi = principals[:, None] * (r * factor) / (factor - 1.0)
    month_idx = np.arange(1, n_months + 1)[None, :]
    active = (month_idx <= terms[:, None]).astype(np.float64)
    cum_survival = np.multiply.accumulate(survival_rates, axis=1)
    loan_cf = emi * active * cum_survival
    investor_waterfalls = loan_cf[:, None, :] * investor_weights[:, :, None]
    return loan_cf, investor_waterfalls

def ufunc_stride_stats(loan_cf, investor_weights):
    outer_sample = np.multiply.outer(investor_weights[0], loan_cf[0, :6])
    bucket_idx = np.arange(0, loan_cf.shape[1], 12)
    annual_totals = np.add.reduceat(loan_cf, bucket_idx, axis=1)
    rolling = np.lib.stride_tricks.sliding_window_view(loan_cf[0], window_shape=3)
    c_arr = np.ascontiguousarray(loan_cf)
    f_arr = np.asfortranarray(loan_cf)
    return {
        "outer_shape": outer_sample.shape,
        "annual_totals_shape": annual_totals.shape,
        "window_shape": rolling.shape,
        "shares_memory": np.shares_memory(loan_cf[0], rolling),
        "c_strides": c_arr.strides,
        "f_strides": f_arr.strides,
    }

@vectorize(["float64(float64, float64, int64)"], target="cpu")
def contract_irr(principal, emi, n):
    if principal <= 0.0 or emi <= 0.0 or n <= 0:
        return np.nan
    lo, hi = -0.5, 1.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        pv, f = 0.0, 1.0
        for j in range(n):
            f *= 1.0 + mid
            pv += emi / f
        if pv > principal:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * 12.0

@njit
def _npv(row, r):
    tot, f = 0.0, 1.0
    for x in row:
        tot += x / f
        f *= 1.0 + r
    return tot

@njit
def _irr_row(row):
    if not np.isfinite(row).all():
        return np.nan
    lo, hi = -0.5, 1.5
    if _npv(row, lo) * _npv(row, hi) > 0.0:
        return np.nan
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _npv(row, lo) * _npv(row, mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi) * 12.0

@guvectorize(["void(float64[:], float64[:])"], "(m)->()")
def irr_gu(row, out):
    out[0] = _irr_row(row)

@njit
def portfolio_irr_serial(cashflows):
    out = np.empty(cashflows.shape[0], dtype=np.float64)
    for i in range(cashflows.shape[0]):
        out[i] = _irr_row(cashflows[i])
    return out

@njit(parallel=True)
def portfolio_irr_parallel(cashflows):
    out = np.empty(cashflows.shape[0], dtype=np.float64)
    for i in prange(cashflows.shape[0]):
        out[i] = _irr_row(cashflows[i])
    return out

def memmap_portfolio_irr(matrix, path=DEFAULT_MEMMAP_PATH, chunk_size=5000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mm = np.memmap(path, dtype="float64", mode="w+", shape=matrix.shape)
    mm[:] = matrix[:]
    mm.flush()
    del mm
    n = matrix.shape[0]
    irrs = np.empty(n, dtype=np.float64)
    mm_read = np.memmap(path, dtype="float64", mode="r", shape=matrix.shape)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        irrs[start:end] = portfolio_irr_parallel(np.array(mm_read[start:end]))
    del mm_read
    return irrs

def store_portfolio_hdf5(metadata, payments, irrs, path=DEFAULT_HDF5_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("loan_metadata", data=metadata)
        f.create_dataset("payments", data=payments, compression="gzip")
        f.create_dataset("portfolio_irr", data=irrs)
    with h5py.File(path, "r") as f:
        return f["loan_metadata"][:], f["portfolio_irr"][:]

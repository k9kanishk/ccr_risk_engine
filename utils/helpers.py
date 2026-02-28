# utils/helpers.py
"""
Utility helpers for CCR Risk Engine
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import List, Dict, Optional


def format_currency(amount: float, currency: str = "USD", millions: bool = False) -> str:
    """Format a currency amount for display"""
    if millions:
        return f"${amount/1e6:.2f}M {currency}"
    return f"${amount:,.0f} {currency}"


def date_to_year_fraction(start: date, end: date) -> float:
    """Convert a date range to year fraction (ACT/365)"""
    return (end - start).days / 365.0


def year_fraction_to_date(start: date, year_fraction: float) -> date:
    """Convert year fraction to date from a start date"""
    days = int(year_fraction * 365.25)
    return start + timedelta(days=days)


def add_business_days(start: date, n: int) -> date:
    """Add n business days to a date (simplified - no holiday calendar)"""
    current = start
    days_added = 0
    while days_added < n:
        current += timedelta(days=1)
        if current.weekday() < 5:  # Mon-Fri
            days_added += 1
    return current


def is_positive_definite(matrix: np.ndarray) -> bool:
    """Check if a matrix is positive definite"""
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_positive_definite(matrix: np.ndarray) -> np.ndarray:
    """Find nearest positive definite matrix (Higham 1988)"""
    B = (matrix + matrix.T) / 2
    _, s, V = np.linalg.svd(B)
    H = np.dot(V.T, np.dot(np.diag(s), V))
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2
    if is_positive_definite(A3):
        return A3
    spacing = np.spacing(np.linalg.norm(matrix))
    I = np.eye(matrix.shape[0])
    k = 1
    while not is_positive_definite(A3):
        mineig = np.min(np.real(np.linalg.eigvals(A3)))
        A3 += I * (-mineig * k**2 + spacing)
        k += 1
    return A3


def summarize_exposures(exposures: Dict) -> pd.DataFrame:
    """Create a summary DataFrame of all counterparty exposures"""
    rows = []
    for cp_id, cp_exp in exposures.items():
        rows.append({
            'Counterparty': cp_id,
            'Max PFE (M)': cp_exp.total_post_collateral.max_pfe / 1e6,
            'EPE (M)': cp_exp.total_post_collateral.expected_positive_exposure / 1e6,
            'Effective EPE (M)': cp_exp.total_post_collateral.effective_epe / 1e6,
            'Peak PFE Time (Y)': cp_exp.total_post_collateral.peak_exposure_time,
            'Gross Notional (M)': cp_exp.gross_notional / 1e6,
        })
    return pd.DataFrame(rows).set_index('Counterparty')

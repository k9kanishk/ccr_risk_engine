# models/curves.py
"""
Curve building utilities and helpers
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from typing import List, Tuple
from datetime import date


def bootstrap_zero_rates_from_par_swaps(tenors: np.ndarray,
                                        par_rates: np.ndarray,
                                        frequency: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap zero rates from par swap rates.

    Args:
        tenors: Tenor points in years
        par_rates: Par swap rates (semi-annual or annual coupon)
        frequency: Coupon frequency per year (2 = semi-annual, 1 = annual)

    Returns:
        (zero_rates, discount_factors)
    """
    dt = 1.0 / frequency
    zero_rates = np.zeros_like(tenors, dtype=float)
    discount_factors = np.zeros_like(tenors, dtype=float)

    # Interpolated zero curve for bootstrapping
    known_tenors = []
    known_zeros = []

    def interp_df(t):
        if len(known_tenors) == 0:
            return np.exp(-par_rates[0] * t)
        spline = CubicSpline(known_tenors, known_zeros)
        return np.exp(-spline(t) * t)

    for i, (T, par) in enumerate(zip(tenors, par_rates)):
        coupon = par * dt

        # Sum PV of all coupon payments up to T
        coupon_pv = 0.0
        t = dt
        while t < T - 1e-10:
            coupon_pv += coupon * interp_df(t)
            t += dt

        # Last payment: coupon + principal
        # PV(T) * (coupon + 1) = 1 - coupon_pv
        pv_T = (1.0 - coupon_pv) / (1.0 + coupon)

        df = pv_T
        discount_factors[i] = df
        zero_rates[i] = -np.log(df) / T if T > 0 else par_rates[i]

        known_tenors.append(T)
        known_zeros.append(zero_rates[i])

    return zero_rates, discount_factors


def nelson_siegel(t: np.ndarray,
                  beta0: float,
                  beta1: float,
                  beta2: float,
                  tau: float) -> np.ndarray:
    """
    Nelson-Siegel parametric yield curve model.

    r(t) = beta0 + beta1*(1-exp(-t/tau))/(t/tau)
           + beta2*((1-exp(-t/tau))/(t/tau) - exp(-t/tau))
    """
    x = t / tau
    factor1 = (1 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return beta0 + beta1 * factor1 + beta2 * factor2


def svensson(t: np.ndarray,
             beta0: float,
             beta1: float,
             beta2: float,
             beta3: float,
             tau1: float,
             tau2: float) -> np.ndarray:
    """
    Svensson (extended Nelson-Siegel) parametric yield curve model.
    """
    x1 = t / tau1
    x2 = t / tau2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3

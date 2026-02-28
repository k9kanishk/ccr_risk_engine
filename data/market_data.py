# data/market_data.py
"""
Market Data Management and Curve Building
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from datetime import date, timedelta
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import pandas as pd


@dataclass
class MarketQuote:
    """Generic market quote"""
    instrument: str
    tenor: str
    value: float
    quote_type: str  # 'rate', 'spread', 'price', 'vol'
    currency: str


@dataclass
class IRCurve:
    """Interest Rate Curve with interpolation"""
    currency: str
    curve_date: date
    tenors: np.ndarray        # In years
    discount_factors: np.ndarray
    zero_rates: np.ndarray    # Continuous compounding

    _spline: CubicSpline = field(init=False, repr=False)

    def __post_init__(self):
        # Build cubic spline on log discount factors for smoothness
        self._spline = CubicSpline(
            self.tenors,
            -np.log(self.discount_factors) / np.maximum(self.tenors, 1e-10)
        )

    def discount_factor(self, t: float) -> float:
        """Get discount factor at time t"""
        if t <= 0:
            return 1.0
        zero_rate = self._spline(t)
        return np.exp(-zero_rate * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Get forward rate between t1 and t2"""
        if t2 <= t1:
            return self.zero_rate(t1)
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return np.log(df1 / df2) / (t2 - t1)

    def zero_rate(self, t: float) -> float:
        """Get zero rate at time t"""
        if t <= 0:
            return self._spline(0.01)
        return self._spline(t)

    def instantaneous_forward(self, t: float) -> float:
        """Get instantaneous forward rate at time t"""
        dt = 0.001
        return self.forward_rate(t, t + dt)


@dataclass
class FXSpot:
    """FX Spot Rate"""
    currency_pair: str  # e.g., 'EURUSD'
    rate: float
    quote_date: date

    @property
    def base_currency(self) -> str:
        return self.currency_pair[:3]

    @property
    def quote_currency(self) -> str:
        return self.currency_pair[3:]


@dataclass
class VolSurface:
    """Volatility Surface for FX or IR"""
    underlying: str
    tenors: np.ndarray
    strikes: np.ndarray  # Moneyness or absolute strikes
    vols: np.ndarray     # Shape: (len(tenors), len(strikes))
    vol_type: str = "lognormal"  # lognormal or normal

    def get_vol(self, tenor: float, strike: float) -> float:
        """Interpolate volatility"""
        from scipy.interpolate import RectBivariateSpline
        spline = RectBivariateSpline(self.tenors, self.strikes, self.vols)
        return float(spline(tenor, strike)[0, 0])

    def get_atm_vol(self, tenor: float) -> float:
        """Get ATM volatility (strike index at midpoint)"""
        mid_strike = self.strikes[len(self.strikes) // 2]
        return self.get_vol(tenor, mid_strike)


class MarketDataStore:
    """Central market data repository"""

    def __init__(self, valuation_date: date):
        self.valuation_date = valuation_date
        self.ir_curves: Dict[str, IRCurve] = {}
        self.fx_spots: Dict[str, FXSpot] = {}
        self.vol_surfaces: Dict[str, VolSurface] = {}
        self.correlation_matrix: Optional[pd.DataFrame] = None

    def add_ir_curve(self, curve: IRCurve):
        self.ir_curves[curve.currency] = curve

    def add_fx_spot(self, fx: FXSpot):
        self.fx_spots[fx.currency_pair] = fx

    def add_vol_surface(self, vol: VolSurface):
        self.vol_surfaces[vol.underlying] = vol

    def get_fx_rate(self, ccy1: str, ccy2: str) -> float:
        """Get FX rate CCY1/CCY2"""
        if ccy1 == ccy2:
            return 1.0

        direct_pair = f"{ccy1}{ccy2}"
        inverse_pair = f"{ccy2}{ccy1}"

        if direct_pair in self.fx_spots:
            return self.fx_spots[direct_pair].rate
        elif inverse_pair in self.fx_spots:
            return 1.0 / self.fx_spots[inverse_pair].rate
        else:
            # Try cross rate via USD
            rate1 = self.get_fx_rate(ccy1, "USD")
            rate2 = self.get_fx_rate("USD", ccy2)
            return rate1 * rate2


def build_sample_market_data(valuation_date: date) -> MarketDataStore:
    """Build sample market data for testing"""
    store = MarketDataStore(valuation_date)

    # USD curve (simplified - using par swap rates)
    usd_tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    usd_rates = np.array([0.053, 0.052, 0.048, 0.042, 0.040, 0.038, 0.037, 0.036, 0.035, 0.034, 0.033])
    usd_dfs = np.exp(-usd_rates * usd_tenors)

    store.add_ir_curve(IRCurve(
        currency="USD",
        curve_date=valuation_date,
        tenors=usd_tenors,
        discount_factors=usd_dfs,
        zero_rates=usd_rates
    ))

    # EUR curve
    eur_tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    eur_rates = np.array([0.038, 0.037, 0.035, 0.032, 0.030, 0.028, 0.027, 0.026, 0.025, 0.024, 0.023])
    eur_dfs = np.exp(-eur_rates * eur_tenors)

    store.add_ir_curve(IRCurve(
        currency="EUR",
        curve_date=valuation_date,
        tenors=eur_tenors,
        discount_factors=eur_dfs,
        zero_rates=eur_rates
    ))

    # GBP curve
    gbp_tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    gbp_rates = np.array([0.051, 0.050, 0.047, 0.044, 0.042, 0.040, 0.039, 0.038, 0.037, 0.036, 0.035])
    gbp_dfs = np.exp(-gbp_rates * gbp_tenors)

    store.add_ir_curve(IRCurve(
        currency="GBP",
        curve_date=valuation_date,
        tenors=gbp_tenors,
        discount_factors=gbp_dfs,
        zero_rates=gbp_rates
    ))

    # JPY curve
    jpy_tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    jpy_rates = np.array([0.001, 0.002, 0.003, 0.005, 0.006, 0.008, 0.010, 0.012, 0.013, 0.014, 0.015])
    jpy_dfs = np.exp(-jpy_rates * jpy_tenors)

    store.add_ir_curve(IRCurve(
        currency="JPY",
        curve_date=valuation_date,
        tenors=jpy_tenors,
        discount_factors=jpy_dfs,
        zero_rates=jpy_rates
    ))

    # FX Spots
    store.add_fx_spot(FXSpot("EURUSD", 1.0850, valuation_date))
    store.add_fx_spot(FXSpot("GBPUSD", 1.2650, valuation_date))
    store.add_fx_spot(FXSpot("USDJPY", 149.50, valuation_date))
    store.add_fx_spot(FXSpot("EURGBP", 0.8575, valuation_date))

    # Volatility surfaces (simplified ATM vols)
    # FX vols
    fx_tenors = np.array([0.25, 0.5, 1, 2, 3, 5])
    strikes = np.array([0.9, 0.95, 1.0, 1.05, 1.1])  # Moneyness

    eurusd_vols = np.array([
        [0.08, 0.075, 0.07, 0.075, 0.08],
        [0.085, 0.08, 0.075, 0.08, 0.085],
        [0.09, 0.085, 0.08, 0.085, 0.09],
        [0.095, 0.09, 0.085, 0.09, 0.095],
        [0.10, 0.095, 0.09, 0.095, 0.10],
        [0.105, 0.10, 0.095, 0.10, 0.105]
    ])

    store.add_vol_surface(VolSurface(
        underlying="EURUSD",
        tenors=fx_tenors,
        strikes=strikes,
        vols=eurusd_vols
    ))

    # IR swaption vols (simplified)
    ir_tenors = np.array([1, 2, 3, 5, 7, 10])
    ir_strikes = np.array([-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05])  # Absolute strikes

    usd_ir_vols = np.array([
        [0.50, 0.45, 0.40, 0.38, 0.40, 0.45, 0.50],
        [0.48, 0.43, 0.38, 0.36, 0.38, 0.43, 0.48],
        [0.45, 0.40, 0.35, 0.33, 0.35, 0.40, 0.45],
        [0.42, 0.37, 0.32, 0.30, 0.32, 0.37, 0.42],
        [0.40, 0.35, 0.30, 0.28, 0.30, 0.35, 0.40],
        [0.38, 0.33, 0.28, 0.26, 0.28, 0.33, 0.38]
    ])

    store.add_vol_surface(VolSurface(
        underlying="USD_SWAPTION",
        tenors=ir_tenors,
        strikes=ir_strikes,
        vols=usd_ir_vols,
        vol_type="normal"
    ))

    # Correlation matrix
    risk_factors = ['USD_IR', 'EUR_IR', 'GBP_IR', 'JPY_IR', 'EURUSD', 'GBPUSD', 'USDJPY']
    corr_data = np.array([
        [1.00, 0.70, 0.65, 0.40, -0.30, -0.25, 0.20],
        [0.70, 1.00, 0.60, 0.35, 0.35, -0.20, 0.15],
        [0.65, 0.60, 1.00, 0.30, -0.20, 0.40, 0.10],
        [0.40, 0.35, 0.30, 1.00, 0.10, 0.05, -0.35],
        [-0.30, 0.35, -0.20, 0.10, 1.00, 0.60, 0.25],
        [-0.25, -0.20, 0.40, 0.05, 0.60, 1.00, 0.20],
        [0.20, 0.15, 0.10, -0.35, 0.25, 0.20, 1.00]
    ])

    store.correlation_matrix = pd.DataFrame(
        corr_data,
        index=risk_factors,
        columns=risk_factors
    )

    return store

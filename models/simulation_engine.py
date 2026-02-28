# models/simulation_engine.py
"""
Monte Carlo Simulation Engine for Risk Factor Evolution
Implements Hull-White for IR and GBM for FX
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from datetime import date
import pandas as pd
from scipy.linalg import cholesky


@dataclass
class HullWhiteParams:
    """Hull-White model parameters"""
    mean_reversion: float = 0.03      # kappa
    volatility: float = 0.01          # sigma
    initial_rate: float = 0.04


@dataclass
class GBMParams:
    """Geometric Brownian Motion parameters for FX"""
    volatility: float = 0.10
    drift: float = 0.0  # Risk-neutral drift (r_domestic - r_foreign)


@dataclass
class SimulationPaths:
    """Container for simulated paths"""
    time_grid: np.ndarray
    ir_paths: Dict[str, np.ndarray]     # currency -> (num_paths, num_times)
    fx_paths: Dict[str, np.ndarray]     # pair -> (num_paths, num_times)
    discount_factor_paths: Dict[str, np.ndarray]  # currency -> (num_paths, num_times)


class MonteCarloEngine:
    """
    Monte Carlo simulation engine for CCR exposure calculation
    """

    def __init__(self,
                 num_paths: int = 5000,
                 time_horizon: float = 5.0,
                 num_time_steps: int = 60,
                 antithetic: bool = True,
                 seed: Optional[int] = None):

        self.num_paths = num_paths
        self.time_horizon = time_horizon
        self.num_time_steps = num_time_steps
        self.antithetic = antithetic
        self.seed = seed

        self.dt = time_horizon / num_time_steps
        self.time_grid = np.linspace(0, time_horizon, num_time_steps + 1)

        # Model parameters by currency/pair
        self.ir_params: Dict[str, HullWhiteParams] = {}
        self.fx_params: Dict[str, GBMParams] = {}
        self.correlation_matrix: Optional[np.ndarray] = None
        self.risk_factors: List[str] = []

    def set_ir_params(self, currency: str, params: HullWhiteParams):
        self.ir_params[currency] = params
        if f"{currency}_IR" not in self.risk_factors:
            self.risk_factors.append(f"{currency}_IR")

    def set_fx_params(self, pair: str, params: GBMParams):
        self.fx_params[pair] = params
        if pair not in self.risk_factors:
            self.risk_factors.append(pair)

    def set_correlation_matrix(self, corr_df: pd.DataFrame):
        """Set correlation matrix from DataFrame"""
        # Reorder to match risk_factors order
        self.correlation_matrix = corr_df.loc[self.risk_factors, self.risk_factors].values

    def _generate_correlated_normals(self) -> np.ndarray:
        """
        Generate correlated standard normal random variables
        Returns: (num_factors, num_paths, num_time_steps)
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        num_factors = len(self.risk_factors)

        if self.antithetic:
            half_paths = self.num_paths // 2
            z_half = np.random.standard_normal((num_factors, half_paths, self.num_time_steps))
            z_independent = np.concatenate([z_half, -z_half], axis=1)
        else:
            z_independent = np.random.standard_normal(
                (num_factors, self.num_paths, self.num_time_steps)
            )

        # Apply Cholesky decomposition for correlation
        if self.correlation_matrix is not None:
            L = cholesky(self.correlation_matrix, lower=True)
            z_correlated = np.einsum('ij,jkl->ikl', L, z_independent)
        else:
            z_correlated = z_independent

        return z_correlated

    def simulate_hull_white(self,
                            currency: str,
                            initial_curve,
                            z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate short rates using Hull-White model

        dr(t) = [theta(t) - kappa*r(t)]dt + sigma*dW(t)

        Returns: (short_rate_paths, discount_factor_paths)
        """
        params = self.ir_params.get(currency, HullWhiteParams())
        kappa = params.mean_reversion
        sigma = params.volatility

        num_paths = z.shape[0]
        r = np.zeros((num_paths, self.num_time_steps + 1))
        r[:, 0] = initial_curve.instantaneous_forward(0)

        sqrt_dt = np.sqrt(self.dt)

        for i in range(self.num_time_steps):
            t = self.time_grid[i]

            # Time-dependent theta for exact fit to initial curve
            f_t = initial_curve.instantaneous_forward(t)
            f_t_dt = initial_curve.instantaneous_forward(t + self.dt)
            df_dt = (f_t_dt - f_t) / self.dt
            theta_t = df_dt + kappa * f_t + (sigma**2 / (2*kappa)) * (1 - np.exp(-2*kappa*t))

            # Euler-Maruyama discretization
            r[:, i+1] = r[:, i] + (theta_t - kappa * r[:, i]) * self.dt + sigma * sqrt_dt * z[:, i]

        # Calculate discount factors (cumulative integral of short rate)
        df_paths = np.zeros((num_paths, self.num_time_steps + 1))
        df_paths[:, 0] = 1.0

        for i in range(self.num_time_steps):
            # Trapezoidal rule for integral
            df_paths[:, i+1] = df_paths[:, i] * np.exp(-0.5 * (r[:, i] + r[:, i+1]) * self.dt)

        return r, df_paths

    def simulate_gbm(self,
                     pair: str,
                     initial_spot: float,
                     domestic_curve,
                     foreign_curve,
                     z: np.ndarray) -> np.ndarray:
        """
        Simulate FX rate using GBM under risk-neutral measure

        dS/S = (r_d - r_f)dt + sigma*dW

        Returns: fx_paths (num_paths, num_time_steps + 1)
        """
        params = self.fx_params.get(pair, GBMParams())
        sigma = params.volatility

        num_paths = z.shape[0]
        s = np.zeros((num_paths, self.num_time_steps + 1))
        s[:, 0] = initial_spot

        sqrt_dt = np.sqrt(self.dt)

        for i in range(self.num_time_steps):
            t = self.time_grid[i]

            # Risk-neutral drift
            r_d = domestic_curve.instantaneous_forward(t)
            r_f = foreign_curve.instantaneous_forward(t)
            drift = r_d - r_f

            # Log-normal simulation
            s[:, i+1] = s[:, i] * np.exp(
                (drift - 0.5 * sigma**2) * self.dt + sigma * sqrt_dt * z[:, i]
            )

        return s

    def run_simulation(self, market_data) -> SimulationPaths:
        """
        Run full Monte Carlo simulation for all risk factors
        """
        # Generate correlated random numbers
        z_all = self._generate_correlated_normals()

        ir_paths = {}
        fx_paths = {}
        df_paths = {}

        factor_idx = 0

        # Simulate IR curves
        for currency, params in self.ir_params.items():
            curve = market_data.ir_curves.get(currency)
            if curve is not None:
                z_ir = z_all[factor_idx, :, :]
                r, df = self.simulate_hull_white(currency, curve, z_ir)
                ir_paths[currency] = r
                df_paths[currency] = df
                factor_idx += 1

        # Simulate FX rates
        for pair, params in self.fx_params.items():
            base_ccy = pair[:3]
            quote_ccy = pair[3:]

            fx_spot = market_data.fx_spots.get(pair)
            if fx_spot is not None:
                domestic_curve = market_data.ir_curves.get(quote_ccy)  # USD for EURUSD
                foreign_curve = market_data.ir_curves.get(base_ccy)   # EUR for EURUSD

                z_fx = z_all[factor_idx, :, :]
                s = self.simulate_gbm(pair, fx_spot.rate, domestic_curve, foreign_curve, z_fx)
                fx_paths[pair] = s
                factor_idx += 1

        return SimulationPaths(
            time_grid=self.time_grid,
            ir_paths=ir_paths,
            fx_paths=fx_paths,
            discount_factor_paths=df_paths
        )

    def get_simulated_curves_at_time(self,
                                     paths: SimulationPaths,
                                     time_idx: int,
                                     path_idx: int,
                                     market_data) -> Dict:
        """
        Build simulated market data at a specific time and path
        for trade revaluation
        """
        from data.market_data import IRCurve

        simulated = {}

        # Build shifted IR curves
        for currency, r_paths in paths.ir_paths.items():
            base_curve = market_data.ir_curves[currency]
            short_rate = r_paths[path_idx, time_idx]

            # Simplified: shift entire curve by difference from initial short rate
            initial_rate = base_curve.instantaneous_forward(0)
            rate_shift = short_rate - initial_rate

            # Create shifted curve
            shifted_zeros = base_curve.zero_rates + rate_shift
            shifted_dfs = np.exp(-shifted_zeros * base_curve.tenors)

            simulated[f"{currency}_curve"] = IRCurve(
                currency=currency,
                curve_date=market_data.valuation_date,
                tenors=base_curve.tenors,
                discount_factors=shifted_dfs,
                zero_rates=shifted_zeros
            )
            simulated[currency] = simulated[f"{currency}_curve"]

        # Add FX rates
        for pair, fx_path in paths.fx_paths.items():
            simulated[pair] = fx_path[path_idx, time_idx]

        return simulated


def setup_simulation_engine(market_data) -> MonteCarloEngine:
    """Setup simulation engine with default parameters"""
    engine = MonteCarloEngine(
        num_paths=5000,
        time_horizon=5.0,
        num_time_steps=60,
        antithetic=True,
        seed=42
    )

    # Set IR parameters for each currency
    engine.set_ir_params("USD", HullWhiteParams(
        mean_reversion=0.03,
        volatility=0.008,
        initial_rate=market_data.ir_curves["USD"].zero_rate(1)
    ))

    engine.set_ir_params("EUR", HullWhiteParams(
        mean_reversion=0.02,
        volatility=0.006,
        initial_rate=market_data.ir_curves["EUR"].zero_rate(1)
    ))

    engine.set_ir_params("GBP", HullWhiteParams(
        mean_reversion=0.025,
        volatility=0.007,
        initial_rate=market_data.ir_curves["GBP"].zero_rate(1)
    ))

    engine.set_ir_params("JPY", HullWhiteParams(
        mean_reversion=0.01,
        volatility=0.004,
        initial_rate=market_data.ir_curves["JPY"].zero_rate(1)
    ))

    # Set FX parameters
    engine.set_fx_params("EURUSD", GBMParams(volatility=0.08))
    engine.set_fx_params("GBPUSD", GBMParams(volatility=0.09))
    engine.set_fx_params("USDJPY", GBMParams(volatility=0.10))

    # Set correlation matrix
    if market_data.correlation_matrix is not None:
        engine.set_correlation_matrix(market_data.correlation_matrix)

    return engine

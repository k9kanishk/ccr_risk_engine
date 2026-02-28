# exposure/exposure_calculator.py
"""
Exposure Calculation Engine - EE, EPE, PFE
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import date
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import logging

from config.settings import SimulationConfig, ExposureType
from models.simulation_engine import SimulationPaths, MonteCarloEngine


@dataclass
class ExposureProfile:
    """Exposure profile over time"""
    time_grid: np.ndarray
    expected_exposure: np.ndarray          # EE(t)
    potential_future_exposure: np.ndarray  # PFE(t)
    expected_negative_exposure: np.ndarray # ENE(t)
    max_pfe: float
    expected_positive_exposure: float      # EPE (time-weighted average of EE)
    effective_epe: float                   # max(EE(t)) up to 1Y
    peak_exposure_time: float              # Time of peak PFE

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame"""
        return pd.DataFrame({
            'Time': self.time_grid,
            'EE': self.expected_exposure,
            'PFE': self.potential_future_exposure,
            'ENE': self.expected_negative_exposure
        })


@dataclass
class NettingSetExposure:
    """Exposure for a single netting set"""
    netting_set_id: str
    counterparty_id: str
    pre_collateral: ExposureProfile
    post_collateral: ExposureProfile
    collateral_held: np.ndarray
    collateral_posted: np.ndarray
    trade_ids: List[str]
    gross_notional: float


@dataclass
class CounterpartyExposure:
    """Aggregated exposure for a counterparty"""
    counterparty_id: str
    netting_sets: Dict[str, NettingSetExposure]
    total_pre_collateral: ExposureProfile
    total_post_collateral: ExposureProfile
    gross_notional: float


class ExposureCalculator:
    """
    Main exposure calculation engine
    """

    def __init__(self,
                 simulation_engine: MonteCarloEngine,
                 confidence_level: float = 0.975):

        self.sim_engine = simulation_engine
        self.confidence_level = confidence_level
        self.logger = logging.getLogger(__name__)

    def calculate_trade_mtm_paths(self,
                                  trade,
                                  paths: SimulationPaths,
                                  market_data,
                                  valuation_date: date) -> np.ndarray:
        """
        Calculate MTM paths for a single trade across all simulations
        Returns: (num_paths, num_time_steps + 1)
        """
        num_paths = self.sim_engine.num_paths
        num_times = len(paths.time_grid)
        mtm_paths = np.zeros((num_paths, num_times))

        # MTM at time 0 (current value)
        mtm_paths[:, 0] = trade.mtm(valuation_date, market_data)

        # Calculate MTM at each future time point
        for t_idx in range(1, num_times):
            t = paths.time_grid[t_idx]
            future_date = valuation_date + pd.Timedelta(days=int(t * 365.25))

            # Check if trade has matured
            if future_date >= trade.maturity_date:
                mtm_paths[:, t_idx:] = 0
                break

            # Calculate MTM for each path
            for path_idx in range(num_paths):
                simulated_market = self.sim_engine.get_simulated_curves_at_time(
                    paths, t_idx, path_idx, market_data
                )
                try:
                    mtm_paths[path_idx, t_idx] = trade.mtm(
                        future_date, market_data, simulated_market
                    )
                except Exception as e:
                    self.logger.warning(f"MTM calculation failed for {trade.trade_id} "
                                        f"at path {path_idx}, time {t_idx}: {e}")
                    mtm_paths[path_idx, t_idx] = mtm_paths[path_idx, t_idx - 1]

        return mtm_paths

    def calculate_netting_set_exposure(self,
                                       trades: List,
                                       netting_set_id: str,
                                       paths: SimulationPaths,
                                       market_data,
                                       valuation_date: date,
                                       csa_params=None) -> np.ndarray:
        """
        Calculate netted exposure for a netting set
        Returns: (num_paths, num_time_steps + 1)
        """
        num_paths = self.sim_engine.num_paths
        num_times = len(paths.time_grid)

        # Aggregate MTM paths for all trades
        netted_mtm = np.zeros((num_paths, num_times))

        for trade in trades:
            trade_mtm = self.calculate_trade_mtm_paths(
                trade, paths, market_data, valuation_date
            )
            netted_mtm += trade_mtm

        return netted_mtm

    def calculate_exposure_metrics(self,
                                   mtm_paths: np.ndarray,
                                   time_grid: np.ndarray) -> ExposureProfile:
        """
        Calculate EE, PFE, ENE from MTM paths
        """
        # Positive exposure (what counterparty owes us)
        positive_exposure = np.maximum(mtm_paths, 0)

        # Negative exposure (what we owe counterparty)
        negative_exposure = np.minimum(mtm_paths, 0)

        # Expected Exposure EE(t) = E[max(V(t), 0)]
        ee = np.mean(positive_exposure, axis=0)

        # Potential Future Exposure PFE(t) = Quantile of max(V(t), 0)
        pfe = np.percentile(positive_exposure, self.confidence_level * 100, axis=0)

        # Expected Negative Exposure ENE(t)
        ene = np.mean(negative_exposure, axis=0)

        # EPE = time-weighted average of EE
        dt = np.diff(time_grid, prepend=0)
        epe = np.sum(ee * dt) / time_grid[-1] if time_grid[-1] > 0 else 0

        # Effective EPE = max EE up to 1 year
        one_year_idx = np.searchsorted(time_grid, 1.0)
        effective_epe = np.max(ee[:one_year_idx + 1]) if one_year_idx > 0 else ee[0]

        # Peak PFE
        max_pfe = np.max(pfe)
        peak_time_idx = np.argmax(pfe)
        peak_time = time_grid[peak_time_idx]

        return ExposureProfile(
            time_grid=time_grid,
            expected_exposure=ee,
            potential_future_exposure=pfe,
            expected_negative_exposure=ene,
            max_pfe=max_pfe,
            expected_positive_exposure=epe,
            effective_epe=effective_epe,
            peak_exposure_time=peak_time
        )

    def calculate_portfolio_exposure(self,
                                     portfolio: List,
                                     market_data,
                                     valuation_date: date,
                                     csa_params: Dict = None) -> Dict[str, CounterpartyExposure]:
        """
        Calculate exposure for entire portfolio, grouped by counterparty and netting set
        """
        from exposure.collateral_model import CollateralModel

        # Run Monte Carlo simulation
        self.logger.info("Running Monte Carlo simulation...")
        paths = self.sim_engine.run_simulation(market_data)

        # Group trades by counterparty and netting set
        counterparty_trades: Dict[str, Dict[str, List]] = {}

        for trade in portfolio:
            cp_id = trade.counterparty_id
            ns_id = trade.netting_set_id

            if cp_id not in counterparty_trades:
                counterparty_trades[cp_id] = {}
            if ns_id not in counterparty_trades[cp_id]:
                counterparty_trades[cp_id][ns_id] = []

            counterparty_trades[cp_id][ns_id].append(trade)

        # Calculate exposure for each counterparty
        results: Dict[str, CounterpartyExposure] = {}

        for cp_id, netting_sets in counterparty_trades.items():
            self.logger.info(f"Calculating exposure for counterparty {cp_id}")

            ns_exposures: Dict[str, NettingSetExposure] = {}
            total_pre_mtm = np.zeros((self.sim_engine.num_paths, len(paths.time_grid)))
            total_post_mtm = np.zeros((self.sim_engine.num_paths, len(paths.time_grid)))
            total_notional = 0

            for ns_id, trades in netting_sets.items():
                # Calculate pre-collateral exposure
                netted_mtm = self.calculate_netting_set_exposure(
                    trades, ns_id, paths, market_data, valuation_date
                )

                pre_collateral = self.calculate_exposure_metrics(
                    netted_mtm, paths.time_grid
                )

                # Apply collateral if CSA exists
                csa = csa_params.get(ns_id) if csa_params else None
                if csa is not None:
                    collateral_model = CollateralModel(csa)
                    collateralized_mtm, collateral_held, collateral_posted = \
                        collateral_model.apply_collateral(netted_mtm, paths.time_grid)

                    post_collateral = self.calculate_exposure_metrics(
                        collateralized_mtm, paths.time_grid
                    )
                else:
                    collateralized_mtm = netted_mtm
                    post_collateral = pre_collateral
                    collateral_held = np.zeros(len(paths.time_grid))
                    collateral_posted = np.zeros(len(paths.time_grid))

                # Sum notional
                trade_notional = sum(t.notional for t in trades)
                total_notional += trade_notional

                ns_exposures[ns_id] = NettingSetExposure(
                    netting_set_id=ns_id,
                    counterparty_id=cp_id,
                    pre_collateral=pre_collateral,
                    post_collateral=post_collateral,
                    collateral_held=collateral_held,
                    collateral_posted=collateral_posted,
                    trade_ids=[t.trade_id for t in trades],
                    gross_notional=trade_notional
                )

                total_pre_mtm += netted_mtm
                total_post_mtm += collateralized_mtm

            # Aggregate counterparty exposure
            total_pre_exposure = self.calculate_exposure_metrics(
                total_pre_mtm, paths.time_grid
            )
            total_post_exposure = self.calculate_exposure_metrics(
                total_post_mtm, paths.time_grid
            )

            results[cp_id] = CounterpartyExposure(
                counterparty_id=cp_id,
                netting_sets=ns_exposures,
                total_pre_collateral=total_pre_exposure,
                total_post_collateral=total_post_exposure,
                gross_notional=total_notional
            )

        return results

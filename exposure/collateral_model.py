# exposure/collateral_model.py
"""
Collateral and CSA Modeling
"""
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
from config.settings import CSAParameters


class CollateralModel:
    """
    Models collateral dynamics under a CSA agreement
    """

    def __init__(self, csa: CSAParameters):
        self.csa = csa

    def calculate_collateral_call(self,
                                  mtm: float,
                                  current_collateral: float) -> Tuple[float, float]:
        """
        Calculate collateral call/return based on current MTM and collateral

        Returns: (collateral_change, new_collateral_balance)
        """
        # Our exposure to counterparty (positive = they owe us)
        if mtm > self.csa.threshold_cpty:
            required_collateral = mtm - self.csa.threshold_cpty
        elif mtm < -self.csa.threshold_self:
            required_collateral = mtm + self.csa.threshold_self  # Negative = we post
        else:
            required_collateral = 0

        # Calculate transfer amount
        transfer = required_collateral - current_collateral

        # Apply MTA
        if abs(transfer) < self.csa.mta_cpty:
            transfer = 0

        # Apply rounding
        if self.csa.rounding > 0:
            transfer = np.round(transfer / self.csa.rounding) * self.csa.rounding

        new_collateral = current_collateral + transfer

        return transfer, new_collateral

    def apply_collateral(self,
                         mtm_paths: np.ndarray,
                         time_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply collateral to MTM paths with MPOR

        Returns: (collateralized_exposure, collateral_held, collateral_posted)

        The MPOR (Margin Period of Risk) creates a lag between collateral
        calls and receipt, meaning exposure during MPOR is uncollateralized.
        """
        num_paths, num_times = mtm_paths.shape

        # Find MPOR lag in time steps
        dt = time_grid[1] - time_grid[0] if len(time_grid) > 1 else 0
        mpor_steps = max(1, int(np.ceil(self.csa.mpor_years / dt))) if dt > 0 else 1

        # Collateral balance tracking
        collateral_balance = np.zeros((num_paths, num_times))
        collateralized_exposure = np.zeros((num_paths, num_times))

        # Average collateral held and posted for reporting
        avg_collateral_held = np.zeros(num_times)
        avg_collateral_posted = np.zeros(num_times)

        for t in range(num_times):
            if t == 0:
                # Initial collateral based on current MTM
                initial_mtm = np.mean(mtm_paths[:, 0])
                _, initial_collateral = self.calculate_collateral_call(initial_mtm, 0)
                collateral_balance[:, 0] = initial_collateral + self.csa.initial_margin
            else:
                # Collateral is based on MTM from MPOR steps ago
                lookback_t = max(0, t - mpor_steps)

                for path in range(num_paths):
                    lagged_mtm = mtm_paths[path, lookback_t]
                    current_coll = collateral_balance[path, t-1]
                    _, new_coll = self.calculate_collateral_call(lagged_mtm, current_coll)
                    collateral_balance[path, t] = new_coll

            # Calculate collateralized exposure
            # Exposure = max(MTM - Collateral, 0)
            for path in range(num_paths):
                net_exposure = mtm_paths[path, t] - collateral_balance[path, t]
                collateralized_exposure[path, t] = max(net_exposure, 0)

            # Track average collateral
            positive_coll = np.maximum(collateral_balance[:, t], 0)
            negative_coll = np.minimum(collateral_balance[:, t], 0)
            avg_collateral_held[t] = np.mean(positive_coll)
            avg_collateral_posted[t] = np.mean(np.abs(negative_coll))

        return collateralized_exposure, avg_collateral_held, avg_collateral_posted

    def calculate_margin_va(self,
                            mtm_paths: np.ndarray,
                            time_grid: np.ndarray,
                            spread: float = 0.02) -> float:
        """
        Calculate Margin Valuation Adjustment (MVA)

        MVA = cost of funding initial margin over life of trades
        """
        _, collateral_held, collateral_posted = self.apply_collateral(
            mtm_paths, time_grid
        )

        # MVA = integral of Expected IM * spread * discount factor
        dt = np.diff(time_grid, prepend=0)
        expected_im = self.csa.initial_margin * np.ones(len(time_grid))

        # Simple MVA calculation
        mva = np.sum(expected_im * spread * dt)

        return mva


def create_sample_csa_params() -> dict:
    """Create sample CSA parameters for testing"""
    return {
        "NS_CP001_CSA1": CSAParameters(
            csa_id="CSA_CP001_001",
            threshold_self=10_000_000,
            threshold_cpty=10_000_000,
            mta_self=500_000,
            mta_cpty=500_000,
            rounding=100_000,
            margin_period_risk=10,
            initial_margin=5_000_000,
            eligible_collateral=["CASH_USD", "CASH_EUR", "UST"],
            rehypothecation_allowed=True
        ),
        "NS_CP002_CSA1": CSAParameters(
            csa_id="CSA_CP002_001",
            threshold_self=5_000_000,
            threshold_cpty=5_000_000,
            mta_self=250_000,
            mta_cpty=250_000,
            rounding=50_000,
            margin_period_risk=10,
            initial_margin=2_000_000,
            eligible_collateral=["CASH_USD"],
            rehypothecation_allowed=False
        ),
        "NS_CP003_CSA1": CSAParameters(
            csa_id="CSA_CP003_001",
            threshold_self=15_000_000,
            threshold_cpty=15_000_000,
            mta_self=1_000_000,
            mta_cpty=1_000_000,
            rounding=100_000,
            margin_period_risk=14,  # Longer MPOR for Asian counterparty
            initial_margin=3_000_000,
            eligible_collateral=["CASH_USD", "CASH_JPY", "JGB"],
            rehypothecation_allowed=True
        )
    }

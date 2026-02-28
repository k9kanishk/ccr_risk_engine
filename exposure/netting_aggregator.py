# exposure/netting_aggregator.py
"""
Netting Set Aggregation Utilities
"""
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass

from exposure.exposure_calculator import ExposureProfile


@dataclass
class NettingBenefit:
    """Quantifies the benefit of netting"""
    netting_set_id: str
    gross_pfe: float       # Sum of individual positive PFEs (no netting)
    netted_pfe: float      # PFE after netting
    netting_factor: float  # netted_pfe / gross_pfe (lower = more benefit)
    netting_benefit: float # gross_pfe - netted_pfe


def calculate_netting_factor(individual_mtm_paths: List[np.ndarray]) -> float:
    """
    Calculate the netting factor for a set of trades.

    Netting factor = netted_exposure / sum(individual_positive_exposures)
    """
    if not individual_mtm_paths:
        return 1.0

    # Gross positive exposure (no netting)
    gross_positive = sum(
        np.mean(np.maximum(paths, 0), axis=0)
        for paths in individual_mtm_paths
    )

    # Netted exposure
    combined = sum(individual_mtm_paths)
    netted_positive = np.mean(np.maximum(combined, 0), axis=0)

    total_gross = np.sum(gross_positive)
    total_netted = np.sum(netted_positive)

    if total_gross == 0:
        return 1.0

    return total_netted / total_gross


def aggregate_netting_sets(netting_set_profiles: Dict[str, ExposureProfile],
                           time_grid: np.ndarray) -> ExposureProfile:
    """
    Aggregate multiple netting set exposure profiles into a single counterparty profile.
    EE and PFE are not simply additive - use conservative sum for PFE.
    """
    if not netting_set_profiles:
        zeros = np.zeros(len(time_grid))
        return ExposureProfile(
            time_grid=time_grid,
            expected_exposure=zeros,
            potential_future_exposure=zeros,
            expected_negative_exposure=zeros,
            max_pfe=0.0,
            expected_positive_exposure=0.0,
            effective_epe=0.0,
            peak_exposure_time=0.0
        )

    # EE is additive across netting sets (independence assumption)
    total_ee = sum(p.expected_exposure for p in netting_set_profiles.values())

    # PFE: sum is conservative (assumes perfect correlation)
    total_pfe = sum(p.potential_future_exposure for p in netting_set_profiles.values())

    total_ene = sum(p.expected_negative_exposure for p in netting_set_profiles.values())

    # Recalculate summary statistics
    dt = np.diff(time_grid, prepend=0)
    epe = np.sum(total_ee * dt) / time_grid[-1] if time_grid[-1] > 0 else 0

    one_year_idx = np.searchsorted(time_grid, 1.0)
    effective_epe = np.max(total_ee[:one_year_idx + 1]) if one_year_idx > 0 else total_ee[0]

    max_pfe = np.max(total_pfe)
    peak_time = time_grid[np.argmax(total_pfe)]

    return ExposureProfile(
        time_grid=time_grid,
        expected_exposure=total_ee,
        potential_future_exposure=total_pfe,
        expected_negative_exposure=total_ene,
        max_pfe=float(max_pfe),
        expected_positive_exposure=float(epe),
        effective_epe=float(effective_epe),
        peak_exposure_time=float(peak_time)
    )

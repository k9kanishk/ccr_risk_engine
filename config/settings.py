# config/settings.py
"""
CCR Engine Configuration Settings
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import yaml
from datetime import date, timedelta
import numpy as np


class ExposureType(Enum):
    PRE_COLLATERAL = "pre_collateral"
    POST_COLLATERAL = "post_collateral"


class BreachSeverity(Enum):
    INFO = "INFO"           # 0-80% utilization
    WARNING = "WARNING"     # 80-95% utilization
    BREACH = "BREACH"       # 95-100% utilization
    CRITICAL = "CRITICAL"   # >100% utilization


@dataclass
class SimulationConfig:
    """Monte Carlo simulation parameters"""
    num_paths: int = 5000
    num_time_steps: int = 60  # Monthly steps
    horizon_years: float = 5.0
    confidence_level_pfe: float = 0.975  # 97.5% for PFE
    antithetic_variates: bool = True
    random_seed: Optional[int] = 42

    @property
    def dt(self) -> float:
        return self.horizon_years / self.num_time_steps

    @property
    def time_grid(self) -> np.ndarray:
        return np.linspace(0, self.horizon_years, self.num_time_steps + 1)


@dataclass
class CSAParameters:
    """Credit Support Annex parameters"""
    csa_id: str
    threshold_self: float = 0.0          # Our threshold (collateral we post above this)
    threshold_cpty: float = 0.0          # Counterparty threshold
    mta_self: float = 500_000            # Minimum Transfer Amount - self
    mta_cpty: float = 500_000            # Minimum Transfer Amount - counterparty
    rounding: float = 100_000            # Rounding amount
    margin_period_risk: int = 10         # MPOR in business days
    initial_margin: float = 0.0          # IM posted
    eligible_collateral: List[str] = field(default_factory=lambda: ["CASH_USD", "CASH_EUR"])
    rehypothecation_allowed: bool = True
    independent_amount: float = 0.0

    @property
    def mpor_years(self) -> float:
        """Convert MPOR to year fraction (assuming 252 business days)"""
        return self.margin_period_risk / 252


@dataclass
class CounterpartyInfo:
    """Counterparty information and limits"""
    counterparty_id: str
    name: str
    rating: str
    sector: str
    country: str
    netting_sets: List[str] = field(default_factory=list)
    pfe_limit: float = 100_000_000       # PFE limit
    ee_limit: float = 50_000_000         # EE limit
    notional_limit: float = 1_000_000_000  # Gross notional limit
    tenor_limit_years: float = 10.0      # Maximum tenor


@dataclass
class EngineConfig:
    """Master configuration"""
    valuation_date: date = field(default_factory=date.today)
    base_currency: str = "USD"
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    reporting_frequency: str = "daily"  # daily, weekly
    breach_escalation_hours: Dict[BreachSeverity, int] = field(
        default_factory=lambda: {
            BreachSeverity.INFO: 0,
            BreachSeverity.WARNING: 24,
            BreachSeverity.BREACH: 4,
            BreachSeverity.CRITICAL: 1
        }
    )


def load_limits_config(filepath: str) -> Dict:
    """Load limits configuration from YAML"""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

# limits/limit_monitor.py
"""
Limit Monitoring and Breach Detection Engine
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date
from enum import Enum
import pandas as pd

from config.settings import BreachSeverity, CounterpartyInfo


@dataclass
class LimitDefinition:
    """Definition of a single limit"""
    limit_id: str
    limit_type: str  # 'PFE', 'EE', 'NOTIONAL', 'TENOR', 'CONCENTRATION'
    limit_value: float
    currency: str = "USD"
    entity_type: str = "COUNTERPARTY"  # COUNTERPARTY, SECTOR, COUNTRY, GLOBAL
    entity_id: str = ""
    effective_date: date = None
    expiry_date: date = None
    approved_by: str = ""

    def is_active(self, as_of_date: date) -> bool:
        if self.effective_date and as_of_date < self.effective_date:
            return False
        if self.expiry_date and as_of_date > self.expiry_date:
            return False
        return True


@dataclass
class LimitUtilization:
    """Current utilization of a limit"""
    limit_id: str
    limit_type: str
    limit_value: float
    current_usage: float
    utilization_pct: float
    severity: BreachSeverity
    entity_id: str
    entity_name: str
    measurement_date: datetime

    @property
    def headroom(self) -> float:
        return self.limit_value - self.current_usage

    @property
    def is_breached(self) -> bool:
        return self.utilization_pct >= 1.0


@dataclass
class BreachEvent:
    """Record of a limit breach"""
    breach_id: str
    limit_id: str
    limit_type: str
    entity_id: str
    entity_name: str
    limit_value: float
    breach_amount: float
    breach_pct: float
    severity: BreachSeverity
    detection_time: datetime
    status: str = "OPEN"  # OPEN, ACKNOWLEDGED, REMEDIATED, CLOSED
    assigned_to: Optional[str] = None
    remediation_deadline: Optional[datetime] = None
    resolution_time: Optional[datetime] = None
    notes: str = ""


class LimitMonitor:
    """
    Central limit monitoring engine
    """

    def __init__(self, limits_config: Dict):
        self.limits: Dict[str, LimitDefinition] = {}
        self.counterparties: Dict[str, CounterpartyInfo] = {}
        self.breach_thresholds = {
            BreachSeverity.INFO: 0.80,
            BreachSeverity.WARNING: 0.95,
            BreachSeverity.BREACH: 1.00,
            BreachSeverity.CRITICAL: 1.10
        }
        self.breach_history: List[BreachEvent] = []

        self._load_config(limits_config)

    def _load_config(self, config: Dict):
        """Load limits configuration"""
        # Load global limits
        global_limits = config.get('global_limits', {})

        if 'total_pfe_limit' in global_limits:
            self.limits['GLOBAL_PFE'] = LimitDefinition(
                limit_id='GLOBAL_PFE',
                limit_type='PFE',
                limit_value=global_limits['total_pfe_limit'],
                entity_type='GLOBAL',
                entity_id='GLOBAL'
            )

        if 'total_ee_limit' in global_limits:
            self.limits['GLOBAL_EE'] = LimitDefinition(
                limit_id='GLOBAL_EE',
                limit_type='EE',
                limit_value=global_limits['total_ee_limit'],
                entity_type='GLOBAL',
                entity_id='GLOBAL'
            )

        # Load counterparty limits
        for cp_id, cp_config in config.get('counterparties', {}).items():
            self.counterparties[cp_id] = CounterpartyInfo(
                counterparty_id=cp_id,
                name=cp_config.get('name', cp_id),
                rating=cp_config.get('rating', 'NR'),
                sector=cp_config.get('sector', 'Unknown'),
                country=cp_config.get('country', 'Unknown'),
                pfe_limit=cp_config.get('pfe_limit', float('inf')),
                ee_limit=cp_config.get('ee_limit', float('inf')),
                notional_limit=cp_config.get('notional_limit', float('inf')),
                tenor_limit_years=cp_config.get('tenor_limit_years', 30)
            )

            # Create limit definitions
            self.limits[f'{cp_id}_PFE'] = LimitDefinition(
                limit_id=f'{cp_id}_PFE',
                limit_type='PFE',
                limit_value=cp_config.get('pfe_limit', float('inf')),
                entity_type='COUNTERPARTY',
                entity_id=cp_id
            )

            self.limits[f'{cp_id}_EE'] = LimitDefinition(
                limit_id=f'{cp_id}_EE',
                limit_type='EE',
                limit_value=cp_config.get('ee_limit', float('inf')),
                entity_type='COUNTERPARTY',
                entity_id=cp_id
            )

            self.limits[f'{cp_id}_NOTIONAL'] = LimitDefinition(
                limit_id=f'{cp_id}_NOTIONAL',
                limit_type='NOTIONAL',
                limit_value=cp_config.get('notional_limit', float('inf')),
                entity_type='COUNTERPARTY',
                entity_id=cp_id
            )

        # Update breach thresholds if provided
        if 'breach_thresholds' in config:
            thresholds = config['breach_thresholds']
            self.breach_thresholds[BreachSeverity.INFO] = thresholds.get('info', 0.80)
            self.breach_thresholds[BreachSeverity.WARNING] = thresholds.get('warning', 0.95)
            self.breach_thresholds[BreachSeverity.BREACH] = thresholds.get('breach', 1.00)
            self.breach_thresholds[BreachSeverity.CRITICAL] = thresholds.get('critical', 1.10)

    def _determine_severity(self, utilization_pct: float) -> BreachSeverity:
        """Determine breach severity based on utilization percentage"""
        if utilization_pct >= self.breach_thresholds[BreachSeverity.CRITICAL]:
            return BreachSeverity.CRITICAL
        elif utilization_pct >= self.breach_thresholds[BreachSeverity.BREACH]:
            return BreachSeverity.BREACH
        elif utilization_pct >= self.breach_thresholds[BreachSeverity.WARNING]:
            return BreachSeverity.WARNING
        else:
            return BreachSeverity.INFO

    def check_counterparty_limits(self,
                                  counterparty_exposure,
                                  as_of_date: date) -> List[LimitUtilization]:
        """
        Check all limits for a counterparty exposure
        """
        cp_id = counterparty_exposure.counterparty_id
        cp_info = self.counterparties.get(cp_id)

        if cp_info is None:
            return []

        utilizations = []
        now = datetime.now()

        # Check PFE limit
        pfe_limit_def = self.limits.get(f'{cp_id}_PFE')
        if pfe_limit_def and pfe_limit_def.is_active(as_of_date):
            max_pfe = counterparty_exposure.total_post_collateral.max_pfe
            util_pct = max_pfe / pfe_limit_def.limit_value if pfe_limit_def.limit_value > 0 else 0

            utilizations.append(LimitUtilization(
                limit_id=pfe_limit_def.limit_id,
                limit_type='PFE',
                limit_value=pfe_limit_def.limit_value,
                current_usage=max_pfe,
                utilization_pct=util_pct,
                severity=self._determine_severity(util_pct),
                entity_id=cp_id,
                entity_name=cp_info.name,
                measurement_date=now
            ))

        # Check EE limit (using EPE)
        ee_limit_def = self.limits.get(f'{cp_id}_EE')
        if ee_limit_def and ee_limit_def.is_active(as_of_date):
            epe = counterparty_exposure.total_post_collateral.expected_positive_exposure
            util_pct = epe / ee_limit_def.limit_value if ee_limit_def.limit_value > 0 else 0

            utilizations.append(LimitUtilization(
                limit_id=ee_limit_def.limit_id,
                limit_type='EE',
                limit_value=ee_limit_def.limit_value,
                current_usage=epe,
                utilization_pct=util_pct,
                severity=self._determine_severity(util_pct),
                entity_id=cp_id,
                entity_name=cp_info.name,
                measurement_date=now
            ))

        # Check notional limit
        notional_limit_def = self.limits.get(f'{cp_id}_NOTIONAL')
        if notional_limit_def and notional_limit_def.is_active(as_of_date):
            gross_notional = counterparty_exposure.gross_notional
            util_pct = gross_notional / notional_limit_def.limit_value if notional_limit_def.limit_value > 0 else 0

            utilizations.append(LimitUtilization(
                limit_id=notional_limit_def.limit_id,
                limit_type='NOTIONAL',
                limit_value=notional_limit_def.limit_value,
                current_usage=gross_notional,
                utilization_pct=util_pct,
                severity=self._determine_severity(util_pct),
                entity_id=cp_id,
                entity_name=cp_info.name,
                measurement_date=now
            ))

        return utilizations

    def check_all_limits(self,
                         exposures: Dict,
                         as_of_date: date) -> Tuple[List[LimitUtilization], List[BreachEvent]]:
        """
        Check all limits across all counterparties
        Returns: (all_utilizations, new_breaches)
        """
        all_utilizations = []
        new_breaches = []

        # Global aggregates
        total_pfe = 0
        total_epe = 0

        for cp_id, cp_exposure in exposures.items():
            utilizations = self.check_counterparty_limits(cp_exposure, as_of_date)
            all_utilizations.extend(utilizations)

            total_pfe += cp_exposure.total_post_collateral.max_pfe
            total_epe += cp_exposure.total_post_collateral.expected_positive_exposure

            # Record breaches
            for util in utilizations:
                if util.is_breached:
                    breach = BreachEvent(
                        breach_id=f"BR_{util.limit_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                        limit_id=util.limit_id,
                        limit_type=util.limit_type,
                        entity_id=util.entity_id,
                        entity_name=util.entity_name,
                        limit_value=util.limit_value,
                        breach_amount=util.current_usage - util.limit_value,
                        breach_pct=util.utilization_pct,
                        severity=util.severity,
                        detection_time=datetime.now()
                    )
                    new_breaches.append(breach)
                    self.breach_history.append(breach)

        # Check global limits
        global_pfe_limit = self.limits.get('GLOBAL_PFE')
        if global_pfe_limit:
            util_pct = total_pfe / global_pfe_limit.limit_value if global_pfe_limit.limit_value > 0 else 0
            all_utilizations.append(LimitUtilization(
                limit_id='GLOBAL_PFE',
                limit_type='PFE',
                limit_value=global_pfe_limit.limit_value,
                current_usage=total_pfe,
                utilization_pct=util_pct,
                severity=self._determine_severity(util_pct),
                entity_id='GLOBAL',
                entity_name='Portfolio Total',
                measurement_date=datetime.now()
            ))

        global_ee_limit = self.limits.get('GLOBAL_EE')
        if global_ee_limit:
            util_pct = total_epe / global_ee_limit.limit_value if global_ee_limit.limit_value > 0 else 0
            all_utilizations.append(LimitUtilization(
                limit_id='GLOBAL_EE',
                limit_type='EE',
                limit_value=global_ee_limit.limit_value,
                current_usage=total_epe,
                utilization_pct=util_pct,
                severity=self._determine_severity(util_pct),
                entity_id='GLOBAL',
                entity_name='Portfolio Total',
                measurement_date=datetime.now()
            ))

        return all_utilizations, new_breaches

    def get_top_counterparties_by_pfe(self,
                                      exposures: Dict,
                                      top_n: int = 10) -> pd.DataFrame:
        """Get top N counterparties ranked by PFE"""
        data = []

        for cp_id, cp_exposure in exposures.items():
            cp_info = self.counterparties.get(cp_id, CounterpartyInfo(
                counterparty_id=cp_id, name=cp_id, rating='NR',
                sector='Unknown', country='Unknown'
            ))

            data.append({
                'Counterparty ID': cp_id,
                'Name': cp_info.name,
                'Rating': cp_info.rating,
                'Max PFE': cp_exposure.total_post_collateral.max_pfe,
                'EPE': cp_exposure.total_post_collateral.expected_positive_exposure,
                'Effective EPE': cp_exposure.total_post_collateral.effective_epe,
                'Gross Notional': cp_exposure.gross_notional,
                'PFE Limit': cp_info.pfe_limit,
                'PFE Utilization %': cp_exposure.total_post_collateral.max_pfe / cp_info.pfe_limit * 100 if cp_info.pfe_limit > 0 else 0
            })

        df = pd.DataFrame(data)
        df = df.sort_values('Max PFE', ascending=False).head(top_n)

        return df

    def generate_utilization_summary(self,
                                     utilizations: List[LimitUtilization]) -> pd.DataFrame:
        """Generate summary DataFrame of all utilizations"""
        data = []

        for util in utilizations:
            data.append({
                'Limit ID': util.limit_id,
                'Type': util.limit_type,
                'Entity': util.entity_name,
                'Limit': util.limit_value,
                'Usage': util.current_usage,
                'Utilization %': util.utilization_pct * 100,
                'Headroom': util.headroom,
                'Severity': util.severity.value,
                'Status': 'BREACH' if util.is_breached else 'OK'
            })

        return pd.DataFrame(data).sort_values('Utilization %', ascending=False)

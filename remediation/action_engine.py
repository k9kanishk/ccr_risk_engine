# remediation/action_engine.py
"""
Remediation Action Recommendation Engine
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum
import numpy as np

from config.settings import BreachSeverity, CSAParameters
from limits.limit_monitor import BreachEvent, LimitUtilization


class RemediationAction(Enum):
    REDUCE_NOTIONAL = "Reduce gross notional exposure"
    ADD_COLLATERAL = "Request additional collateral"
    LOWER_THRESHOLD = "Negotiate lower CSA threshold"
    SHORTEN_MPOR = "Reduce margin period of risk"
    NOVATE = "Novate trades to another counterparty"
    COMPRESSION = "Portfolio compression"
    ADD_INITIAL_MARGIN = "Post additional initial margin"
    HEDGE = "Add offsetting hedges"
    TERMINATE = "Early termination of trades"
    OBTAIN_GUARANTEE = "Obtain parent guarantee"
    REQUEST_LIMIT_INCREASE = "Request temporary limit increase"


@dataclass
class RemediationRecommendation:
    """A single remediation recommendation"""
    action: RemediationAction
    priority: int
    estimated_impact_usd: float
    implementation_complexity: str  # LOW, MEDIUM, HIGH
    timeline_days: int
    description: str
    affected_trades: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'Action': self.action.value,
            'Priority': self.priority,
            'Estimated Impact (USD)': f"${self.estimated_impact_usd:,.0f}",
            'Complexity': self.implementation_complexity,
            'Timeline': f"{self.timeline_days} days",
            'Description': self.description
        }


@dataclass
class RemediationPlan:
    """Complete remediation plan for a breach"""
    breach_event: BreachEvent
    recommendations: List[RemediationRecommendation]
    target_utilization: float
    created_at: datetime
    deadline: datetime
    status: str = "PENDING"

    @property
    def total_estimated_impact(self) -> float:
        return sum(r.estimated_impact_usd for r in self.recommendations)


class RemediationEngine:
    """
    Engine to generate remediation recommendations for limit breaches
    """

    def __init__(self, csa_params: Dict[str, CSAParameters] = None):
        self.csa_params = csa_params or {}

        # Action parameters - impact and complexity estimates
        self.action_params = {
            RemediationAction.REDUCE_NOTIONAL: {
                'pfe_impact_pct': 0.15,  # 15% PFE reduction per 10% notional reduction
                'complexity': 'MEDIUM',
                'timeline_days': 5
            },
            RemediationAction.ADD_COLLATERAL: {
                'pfe_impact_pct': 0.20,  # Direct reduction
                'complexity': 'LOW',
                'timeline_days': 2
            },
            RemediationAction.LOWER_THRESHOLD: {
                'pfe_impact_pct': 0.25,
                'complexity': 'HIGH',
                'timeline_days': 30
            },
            RemediationAction.SHORTEN_MPOR: {
                'pfe_impact_pct': 0.10,
                'complexity': 'MEDIUM',
                'timeline_days': 14
            },
            RemediationAction.NOVATE: {
                'pfe_impact_pct': 0.50,
                'complexity': 'HIGH',
                'timeline_days': 45
            },
            RemediationAction.COMPRESSION: {
                'pfe_impact_pct': 0.30,
                'complexity': 'MEDIUM',
                'timeline_days': 21
            },
            RemediationAction.ADD_INITIAL_MARGIN: {
                'pfe_impact_pct': 0.15,
                'complexity': 'MEDIUM',
                'timeline_days': 7
            },
            RemediationAction.HEDGE: {
                'pfe_impact_pct': 0.20,
                'complexity': 'MEDIUM',
                'timeline_days': 3
            },
            RemediationAction.TERMINATE: {
                'pfe_impact_pct': 1.00,
                'complexity': 'HIGH',
                'timeline_days': 30
            }
        }

    def analyze_breach(self,
                       breach: BreachEvent,
                       counterparty_exposure,
                       netting_set_id: str = None) -> List[RemediationRecommendation]:
        """
        Analyze a breach and generate recommendations
        """
        recommendations = []

        breach_amount = breach.breach_amount

        # Get CSA if available
        csa = self.csa_params.get(netting_set_id) if netting_set_id else None

        if breach.limit_type == 'PFE':
            recommendations.extend(self._pfe_breach_actions(
                breach, counterparty_exposure, csa, breach_amount
            ))
        elif breach.limit_type == 'EE':
            recommendations.extend(self._ee_breach_actions(
                breach, counterparty_exposure, csa, breach_amount
            ))
        elif breach.limit_type == 'NOTIONAL':
            recommendations.extend(self._notional_breach_actions(
                breach, counterparty_exposure, breach_amount
            ))

        # Sort by priority
        recommendations.sort(key=lambda x: x.priority)

        return recommendations

    def _pfe_breach_actions(self,
                            breach: BreachEvent,
                            exposure,
                            csa: Optional[CSAParameters],
                            breach_amount: float) -> List[RemediationRecommendation]:
        """Generate recommendations for PFE breaches"""
        recs = []
        priority = 1

        # 1. Request additional collateral (fastest)
        if csa is not None:
            collateral_needed = breach_amount * 1.1  # 10% buffer
            recs.append(RemediationRecommendation(
                action=RemediationAction.ADD_COLLATERAL,
                priority=priority,
                estimated_impact_usd=min(collateral_needed, breach_amount),
                implementation_complexity='LOW',
                timeline_days=2,
                description=f"Request ${collateral_needed:,.0f} additional collateral to reduce exposure",
                prerequisites=['Counterparty approval', 'Eligible collateral available']
            ))
            priority += 1

        # 2. Reduce notional on largest trades
        notional_reduction_needed = breach_amount / 0.15  # Rough estimate
        recs.append(RemediationRecommendation(
            action=RemediationAction.REDUCE_NOTIONAL,
            priority=priority,
            estimated_impact_usd=breach_amount * 0.8,
            implementation_complexity='MEDIUM',
            timeline_days=5,
            description=f"Reduce notional by ~${notional_reduction_needed:,.0f} on largest trades",
            prerequisites=['Trading desk approval', 'Unwind costs acceptable']
        ))
        priority += 1

        # 3. Add offsetting hedges
        recs.append(RemediationRecommendation(
            action=RemediationAction.HEDGE,
            priority=priority,
            estimated_impact_usd=breach_amount * 0.5,
            implementation_complexity='MEDIUM',
            timeline_days=3,
            description="Add offsetting trades to reduce directional exposure",
            prerequisites=['Market liquidity', 'Hedge effectiveness analysis']
        ))
        priority += 1

        # 4. Shorten MPOR (if CSA exists and MPOR > 10)
        if csa is not None and csa.margin_period_risk > 10:
            mpor_impact = breach_amount * 0.1 * (csa.margin_period_risk - 10) / 10
            recs.append(RemediationRecommendation(
                action=RemediationAction.SHORTEN_MPOR,
                priority=priority,
                estimated_impact_usd=mpor_impact,
                implementation_complexity='MEDIUM',
                timeline_days=14,
                description=f"Negotiate MPOR reduction from {csa.margin_period_risk} to 10 days",
                prerequisites=['CSA amendment', 'Legal review']
            ))
            priority += 1

        # 5. Lower CSA threshold (longer term)
        if csa is not None and csa.threshold_cpty > 0:
            threshold_impact = min(csa.threshold_cpty, breach_amount)
            recs.append(RemediationRecommendation(
                action=RemediationAction.LOWER_THRESHOLD,
                priority=priority,
                estimated_impact_usd=threshold_impact,
                implementation_complexity='HIGH',
                timeline_days=30,
                description=f"Negotiate threshold reduction from ${csa.threshold_cpty:,.0f} to zero",
                prerequisites=['CSA renegotiation', 'Counterparty agreement', 'Legal documentation']
            ))
            priority += 1

        # 6. Portfolio compression
        if exposure.gross_notional > breach.limit_value * 5:  # High notional relative to limit
            recs.append(RemediationRecommendation(
                action=RemediationAction.COMPRESSION,
                priority=priority,
                estimated_impact_usd=breach_amount * 0.3,
                implementation_complexity='MEDIUM',
                timeline_days=21,
                description="Execute multilateral compression cycle to reduce gross notional",
                prerequisites=['Compression service engagement', 'Trade identification']
            ))
            priority += 1

        # 7. Novation (for severe breaches)
        if breach.severity in [BreachSeverity.CRITICAL, BreachSeverity.BREACH]:
            recs.append(RemediationRecommendation(
                action=RemediationAction.NOVATE,
                priority=priority,
                estimated_impact_usd=breach_amount,
                implementation_complexity='HIGH',
                timeline_days=45,
                description="Novate selected trades to alternative counterparty",
                prerequisites=['Alternative counterparty identified', 'Novation fees acceptable',
                               'Counterparty consent']
            ))
            priority += 1

        return recs

    def _ee_breach_actions(self,
                           breach: BreachEvent,
                           exposure,
                           csa: Optional[CSAParameters],
                           breach_amount: float) -> List[RemediationRecommendation]:
        """Generate recommendations for EE/EPE breaches"""
        recs = []
        priority = 1

        # Similar to PFE but with focus on average exposure
        if csa is not None:
            recs.append(RemediationRecommendation(
                action=RemediationAction.ADD_COLLATERAL,
                priority=priority,
                estimated_impact_usd=breach_amount,
                implementation_complexity='LOW',
                timeline_days=2,
                description=f"Request ${breach_amount:,.0f} additional collateral",
                prerequisites=[]
            ))
            priority += 1

            if csa.threshold_cpty > 0:
                recs.append(RemediationRecommendation(
                    action=RemediationAction.LOWER_THRESHOLD,
                    priority=priority,
                    estimated_impact_usd=min(csa.threshold_cpty, breach_amount),
                    implementation_complexity='HIGH',
                    timeline_days=30,
                    description="Negotiate lower threshold to reduce average exposure",
                    prerequisites=['CSA renegotiation']
                ))
                priority += 1

        recs.append(RemediationRecommendation(
            action=RemediationAction.HEDGE,
            priority=priority,
            estimated_impact_usd=breach_amount * 0.6,
            implementation_complexity='MEDIUM',
            timeline_days=3,
            description="Add delta-hedging trades to reduce expected exposure",
            prerequisites=[]
        ))

        return recs

    def _notional_breach_actions(self,
                                 breach: BreachEvent,
                                 exposure,
                                 breach_amount: float) -> List[RemediationRecommendation]:
        """Generate recommendations for notional limit breaches"""
        recs = []

        recs.append(RemediationRecommendation(
            action=RemediationAction.COMPRESSION,
            priority=1,
            estimated_impact_usd=breach_amount * 0.5,
            implementation_complexity='MEDIUM',
            timeline_days=21,
            description=f"Compress portfolio to reduce gross notional by ${breach_amount:,.0f}",
            prerequisites=['Compression cycle available']
        ))

        recs.append(RemediationRecommendation(
            action=RemediationAction.REDUCE_NOTIONAL,
            priority=2,
            estimated_impact_usd=breach_amount,
            implementation_complexity='MEDIUM',
            timeline_days=5,
            description="Unwind or reduce largest trades",
            prerequisites=[]
        ))

        recs.append(RemediationRecommendation(
            action=RemediationAction.NOVATE,
            priority=3,
            estimated_impact_usd=breach_amount,
            implementation_complexity='HIGH',
            timeline_days=45,
            description="Novate excess notional to alternative counterparties",
            prerequisites=[]
        ))

        return recs

    def create_remediation_plan(self,
                                breach: BreachEvent,
                                counterparty_exposure,
                                netting_set_id: str = None) -> RemediationPlan:
        """
        Create a complete remediation plan for a breach
        """
        recommendations = self.analyze_breach(breach, counterparty_exposure, netting_set_id)

        # Determine deadline based on severity
        deadline_hours = {
            BreachSeverity.CRITICAL: 24,
            BreachSeverity.BREACH: 72,
            BreachSeverity.WARNING: 168,  # 1 week
            BreachSeverity.INFO: 336      # 2 weeks
        }

        deadline = datetime.now() + timedelta(hours=deadline_hours.get(breach.severity, 168))

        return RemediationPlan(
            breach_event=breach,
            recommendations=recommendations,
            target_utilization=0.90,  # Target 90% utilization
            created_at=datetime.now(),
            deadline=deadline,
            status="PENDING"
        )

    def generate_remediation_checklist(self,
                                       plans: List[RemediationPlan]) -> str:
        """
        Generate a text-based remediation checklist
        """
        lines = [
            "=" * 80,
            "REMEDIATION ACTION CHECKLIST",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80,
            ""
        ]

        for i, plan in enumerate(plans, 1):
            breach = plan.breach_event
            lines.extend([
                f"BREACH #{i}: {breach.entity_name} - {breach.limit_type}",
                f"  Severity: {breach.severity.value}",
                f"  Breach Amount: ${breach.breach_amount:,.0f}",
                f"  Deadline: {plan.deadline.strftime('%Y-%m-%d %H:%M')}",
                ""
            ])

            lines.append("  RECOMMENDED ACTIONS:")
            for j, rec in enumerate(plan.recommendations, 1):
                status_box = "[ ]"  # Unchecked
                lines.extend([
                    f"    {status_box} {j}. {rec.action.value}",
                    f"        Impact: {rec.estimated_impact_usd:,.0f} USD",
                    f"        Timeline: {rec.timeline_days} days",
                    f"        Complexity: {rec.implementation_complexity}",
                ])
                if rec.prerequisites:
                    lines.append(f"        Prerequisites: {', '.join(rec.prerequisites)}")
                lines.append("")

            lines.append("-" * 80)
            lines.append("")

        return "\n".join(lines)

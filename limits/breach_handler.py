# limits/breach_handler.py
"""
Breach Handling and Escalation Logic
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging

from config.settings import BreachSeverity
from limits.limit_monitor import BreachEvent


@dataclass
class EscalationContact:
    """Contact for breach escalation"""
    name: str
    email: str
    role: str
    severity_levels: List[BreachSeverity] = field(default_factory=list)


@dataclass
class EscalationRecord:
    """Record of an escalation action"""
    breach_id: str
    escalated_to: str
    escalation_time: datetime
    method: str  # EMAIL, PHONE, SYSTEM
    severity: BreachSeverity
    message: str
    acknowledged: bool = False
    acknowledged_time: Optional[datetime] = None


class BreachHandler:
    """
    Handles breach detection, escalation and tracking
    """

    def __init__(self, escalation_contacts: List[EscalationContact] = None):
        self.escalation_contacts = escalation_contacts or []
        self.escalation_records: List[EscalationRecord] = []
        self.logger = logging.getLogger(__name__)

        # Default escalation timelines (hours)
        self.escalation_timelines = {
            BreachSeverity.CRITICAL: 1,
            BreachSeverity.BREACH: 4,
            BreachSeverity.WARNING: 24,
            BreachSeverity.INFO: 0,  # No escalation required
        }

    def handle_breach(self, breach: BreachEvent) -> List[EscalationRecord]:
        """
        Process a breach event and trigger appropriate escalations
        """
        records = []

        if breach.severity == BreachSeverity.INFO:
            self.logger.info(f"INFO: {breach.entity_name} {breach.limit_type} at "
                             f"{breach.breach_pct*100:.1f}% utilization")
            return records

        # Find contacts for this severity
        contacts = [c for c in self.escalation_contacts
                    if breach.severity in c.severity_levels]

        for contact in contacts:
            message = self._format_breach_message(breach)
            record = EscalationRecord(
                breach_id=breach.breach_id,
                escalated_to=contact.email,
                escalation_time=datetime.now(),
                method='EMAIL',
                severity=breach.severity,
                message=message
            )
            self.escalation_records.append(record)
            records.append(record)

            self.logger.warning(
                f"Breach escalated to {contact.name} ({contact.email}): "
                f"{breach.entity_name} - {breach.limit_type} "
                f"[{breach.severity.value}]"
            )

        return records

    def handle_all_breaches(self, breaches: List[BreachEvent]) -> List[EscalationRecord]:
        """Process all breach events"""
        all_records = []
        for breach in breaches:
            records = self.handle_breach(breach)
            all_records.extend(records)
        return all_records

    def _format_breach_message(self, breach: BreachEvent) -> str:
        """Format a breach notification message"""
        return (
            f"LIMIT BREACH ALERT [{breach.severity.value}]\n"
            f"Entity: {breach.entity_name}\n"
            f"Limit Type: {breach.limit_type}\n"
            f"Limit Value: ${breach.limit_value:,.0f}\n"
            f"Current Usage: ${breach.limit_value + breach.breach_amount:,.0f}\n"
            f"Breach Amount: ${breach.breach_amount:,.0f}\n"
            f"Utilization: {breach.breach_pct*100:.1f}%\n"
            f"Detection Time: {breach.detection_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )

    def get_unacknowledged_breaches(self) -> List[EscalationRecord]:
        """Get all escalations that have not been acknowledged"""
        return [r for r in self.escalation_records if not r.acknowledged]

    def acknowledge_breach(self, breach_id: str, acknowledged_by: str) -> bool:
        """Mark a breach escalation as acknowledged"""
        for record in self.escalation_records:
            if record.breach_id == breach_id and not record.acknowledged:
                record.acknowledged = True
                record.acknowledged_time = datetime.now()
                self.logger.info(f"Breach {breach_id} acknowledged by {acknowledged_by}")
                return True
        return False

    def get_breach_summary(self) -> Dict:
        """Get a summary of all escalation records"""
        total = len(self.escalation_records)
        acknowledged = sum(1 for r in self.escalation_records if r.acknowledged)
        by_severity = {}
        for severity in BreachSeverity:
            by_severity[severity.value] = sum(
                1 for r in self.escalation_records if r.severity == severity
            )
        return {
            'total_escalations': total,
            'acknowledged': acknowledged,
            'pending': total - acknowledged,
            'by_severity': by_severity
        }

# data/portfolio_loader.py
"""
Portfolio Loading Utilities
"""
import csv
import json
from datetime import date, datetime
from typing import List, Dict, Optional
from models.instruments import Trade


def load_portfolio_from_json(filepath: str) -> List[Dict]:
    """Load raw trade data from a JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_portfolio_from_csv(filepath: str) -> List[Dict]:
    """Load raw trade data from a CSV file"""
    trades = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            trades.append(dict(row))
    return trades


def parse_date(date_str: str) -> date:
    """Parse date string in multiple formats"""
    for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y%m%d'):
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unable to parse date: {date_str}")


def filter_portfolio_by_counterparty(portfolio: List[Trade],
                                     counterparty_ids: List[str]) -> List[Trade]:
    """Filter portfolio to specific counterparties"""
    return [t for t in portfolio if t.counterparty_id in counterparty_ids]


def filter_portfolio_by_netting_set(portfolio: List[Trade],
                                    netting_set_ids: List[str]) -> List[Trade]:
    """Filter portfolio to specific netting sets"""
    return [t for t in portfolio if t.netting_set_id in netting_set_ids]


def group_by_counterparty(portfolio: List[Trade]) -> Dict[str, List[Trade]]:
    """Group trades by counterparty ID"""
    groups: Dict[str, List[Trade]] = {}
    for trade in portfolio:
        if trade.counterparty_id not in groups:
            groups[trade.counterparty_id] = []
        groups[trade.counterparty_id].append(trade)
    return groups


def group_by_netting_set(portfolio: List[Trade]) -> Dict[str, List[Trade]]:
    """Group trades by netting set ID"""
    groups: Dict[str, List[Trade]] = {}
    for trade in portfolio:
        if trade.netting_set_id not in groups:
            groups[trade.netting_set_id] = []
        groups[trade.netting_set_id].append(trade)
    return groups

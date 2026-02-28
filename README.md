# CCR Risk Engine

Counterparty Credit Risk (CCR) engine for computing Potential Future Exposure (PFE), Expected Exposure (EE), and Expected Positive Exposure (EPE) for OTC derivative portfolios.

## Project Structure

```
ccr_risk_engine/
├── config/
│   ├── settings.py          # Engine configuration dataclasses
│   └── limits_config.yaml   # Counterparty limits and breach thresholds
├── data/
│   ├── market_data.py       # IR curves, FX spots, vol surfaces
│   └── portfolio_loader.py  # Trade loading utilities
├── models/
│   ├── curves.py            # Curve building (bootstrap, Nelson-Siegel)
│   ├── instruments.py       # IRS, FX Forward, FX Swap definitions
│   └── simulation_engine.py # Hull-White IR + GBM FX Monte Carlo
├── exposure/
│   ├── exposure_calculator.py  # EE, PFE, EPE calculation
│   ├── collateral_model.py     # CSA/collateral dynamics with MPOR
│   └── netting_aggregator.py   # Netting set aggregation
├── limits/
│   ├── limit_monitor.py     # Limit utilization and breach detection
│   └── breach_handler.py    # Escalation and acknowledgement
├── remediation/
│   └── action_engine.py     # Remediation recommendation engine
├── reporting/
│   ├── visualizations.py    # Matplotlib exposure charts
│   └── pdf_generator.py     # ReportLab PDF report generation
├── utils/
│   └── helpers.py           # Shared utility functions
├── main.py                  # Pipeline entry point
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from main import run_ccr_engine
from datetime import date

exposures, utilizations, breaches, plans = run_ccr_engine(
    valuation_date=date.today(),
    output_dir="./reports"
)
```

Or run directly:

```bash
python main.py
```

## Key Concepts

| Metric | Description |
|--------|-------------|
| **EE** | Expected Exposure — average positive MTM across simulated paths |
| **PFE** | Potential Future Exposure — 97.5th percentile of positive MTM |
| **EPE** | Expected Positive Exposure — time-weighted average of EE |
| **MPOR** | Margin Period of Risk — lag between collateral call and receipt |
| **CSA** | Credit Support Annex — collateral agreement parameters |

## Models

- **Interest Rates**: Hull-White one-factor model calibrated to initial yield curve
- **FX Rates**: Geometric Brownian Motion under risk-neutral measure
- **Correlations**: Cholesky decomposition of a 7-factor correlation matrix
- **Collateral**: CSA simulation with threshold, MTA, rounding, and MPOR

# main.py
"""
CCR Risk Engine - Main Entry Point
"""
import logging
import sys
from datetime import date

from config.settings import EngineConfig, SimulationConfig, load_limits_config
from data.market_data import build_sample_market_data
from models.instruments import create_sample_portfolio
from models.simulation_engine import setup_simulation_engine
from exposure.exposure_calculator import ExposureCalculator
from exposure.collateral_model import create_sample_csa_params
from limits.limit_monitor import LimitMonitor
from limits.breach_handler import BreachHandler
from remediation.action_engine import RemediationEngine
from reporting.visualizations import CCRVisualizer
from reporting.pdf_generator import CCRReportGenerator


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def run_ccr_engine(valuation_date: date = None, output_dir: str = "./reports"):
    """
    Run the full CCR risk engine pipeline.

    Steps:
    1. Load configuration and market data
    2. Build portfolio and CSA parameters
    3. Run Monte Carlo simulation
    4. Calculate exposure profiles (EE, PFE, EPE)
    5. Check limits and detect breaches
    6. Generate remediation recommendations
    7. Produce PDF report
    """
    setup_logging()
    logger = logging.getLogger(__name__)

    if valuation_date is None:
        valuation_date = date.today()

    logger.info(f"Starting CCR Engine | Valuation Date: {valuation_date}")

    # 1. Configuration
    config = EngineConfig(valuation_date=valuation_date)
    limits_config = load_limits_config("config/limits_config.yaml")

    # 2. Market data
    logger.info("Loading market data...")
    market_data = build_sample_market_data(valuation_date)

    # 3. Portfolio
    logger.info("Building portfolio...")
    portfolio = create_sample_portfolio(valuation_date)
    csa_params = create_sample_csa_params()
    logger.info(f"Portfolio: {len(portfolio)} trades")

    # 4. Simulation engine
    logger.info("Setting up simulation engine...")
    sim_engine = setup_simulation_engine(market_data)

    # 5. Exposure calculation
    logger.info("Calculating exposures...")
    calculator = ExposureCalculator(
        simulation_engine=sim_engine,
        confidence_level=config.simulation.confidence_level_pfe
    )
    exposures = calculator.calculate_portfolio_exposure(
        portfolio=portfolio,
        market_data=market_data,
        valuation_date=valuation_date,
        csa_params=csa_params
    )
    logger.info(f"Exposure calculated for {len(exposures)} counterparties")

    # 6. Limit monitoring
    logger.info("Checking limits...")
    limit_monitor = LimitMonitor(limits_config)
    utilizations, breaches = limit_monitor.check_all_limits(exposures, valuation_date)
    utilization_df = limit_monitor.generate_utilization_summary(utilizations)

    if breaches:
        logger.warning(f"Detected {len(breaches)} limit breach(es)")
        breach_handler = BreachHandler()
        breach_handler.handle_all_breaches(breaches)
    else:
        logger.info("No limit breaches detected")

    # 7. Remediation
    remediation_engine = RemediationEngine(csa_params=csa_params)
    remediation_plans = []
    for breach in breaches:
        cp_exposure = exposures.get(breach.entity_id)
        if cp_exposure:
            plan = remediation_engine.create_remediation_plan(breach, cp_exposure)
            remediation_plans.append(plan)

    if remediation_plans:
        checklist = remediation_engine.generate_remediation_checklist(remediation_plans)
        logger.info("Remediation checklist:\n" + checklist)

    # 8. Report
    logger.info("Generating PDF report...")
    reporter = CCRReportGenerator(output_dir=output_dir)
    report_path = reporter.generate_daily_report(
        exposures=exposures,
        utilizations=utilization_df,
        breaches=breaches,
        remediation_plans=remediation_plans,
        valuation_date=valuation_date
    )
    logger.info(f"Report saved: {report_path}")

    # Print summary to console
    print("\n" + "=" * 60)
    print("CCR RISK ENGINE SUMMARY")
    print("=" * 60)
    print(f"Valuation Date : {valuation_date}")
    print(f"Counterparties : {len(exposures)}")
    print(f"Trades         : {len(portfolio)}")
    print(f"Breaches       : {len(breaches)}")
    print(f"Report         : {report_path}")
    print("=" * 60)
    print("\nLimit Utilization:")
    print(utilization_df.to_string(index=False))

    return exposures, utilizations, breaches, remediation_plans


if __name__ == "__main__":
    run_ccr_engine()

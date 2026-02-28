# models/instruments.py
"""
Derivative Instrument Definitions - IRS and FX Swaps
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from datetime import date, timedelta
from enum import Enum
import numpy as np
from abc import ABC, abstractmethod


class PayReceive(Enum):
    PAY = "PAY"
    RECEIVE = "RECEIVE"


class DayCountConvention(Enum):
    ACT360 = "ACT/360"
    ACT365 = "ACT/365"
    THIRTY360 = "30/360"
    ACTACT = "ACT/ACT"

    def year_fraction(self, start: date, end: date) -> float:
        days = (end - start).days
        if self == DayCountConvention.ACT360:
            return days / 360
        elif self == DayCountConvention.ACT365:
            return days / 365
        elif self == DayCountConvention.THIRTY360:
            d1, d2 = min(start.day, 30), min(end.day, 30)
            m1, m2 = start.month, end.month
            y1, y2 = start.year, end.year
            return (360*(y2-y1) + 30*(m2-m1) + (d2-d1)) / 360
        else:  # ACT/ACT simplified
            return days / 365.25


class Frequency(Enum):
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months(self) -> int:
        return 12 // self.value


@dataclass
class CashFlow:
    """Single cash flow"""
    pay_date: date
    amount: float
    currency: str
    accrual_start: date
    accrual_end: date
    is_fixed: bool
    fixing_date: Optional[date] = None
    rate: Optional[float] = None  # Fixed rate or spread


@dataclass
class Trade(ABC):
    """Base class for all trades"""
    trade_id: str
    counterparty_id: str
    netting_set_id: str
    trade_date: date
    maturity_date: date
    currency: str
    notional: float

    @abstractmethod
    def generate_cashflows(self, valuation_date: date) -> List[CashFlow]:
        pass

    @abstractmethod
    def mtm(self, valuation_date: date, market_data, simulated_rates: dict = None) -> float:
        """Calculate mark-to-market value"""
        pass

    @property
    def remaining_tenor(self) -> float:
        """Remaining tenor in years from today"""
        return (self.maturity_date - date.today()).days / 365.25


@dataclass
class IRSLeg:
    """Interest Rate Swap Leg"""
    currency: str
    notional: float
    pay_receive: PayReceive
    is_fixed: bool
    rate_or_spread: float  # Fixed rate or spread over index
    frequency: Frequency
    day_count: DayCountConvention
    index: Optional[str] = None  # e.g., 'USD-LIBOR-3M', 'EUR-EURIBOR-6M'


@dataclass
class InterestRateSwap(Trade):
    """Vanilla Interest Rate Swap"""
    fixed_leg: IRSLeg = None
    floating_leg: IRSLeg = None

    def __post_init__(self):
        if self.fixed_leg is None or self.floating_leg is None:
            raise ValueError("Both legs must be specified")

    def generate_schedule(self, start_date: date, end_date: date,
                          frequency: Frequency) -> List[Tuple[date, date]]:
        """Generate payment schedule"""
        schedule = []
        current = start_date
        months_step = frequency.months

        while current < end_date:
            period_end = min(
                date(current.year + (current.month + months_step - 1) // 12,
                     ((current.month + months_step - 1) % 12) + 1,
                     min(current.day, 28)),
                end_date
            )
            schedule.append((current, period_end))
            current = period_end

        return schedule

    def generate_cashflows(self, valuation_date: date) -> List[CashFlow]:
        """Generate all future cashflows"""
        cashflows = []

        # Fixed leg cashflows
        fixed_schedule = self.generate_schedule(
            self.trade_date, self.maturity_date, self.fixed_leg.frequency
        )

        for accrual_start, accrual_end in fixed_schedule:
            if accrual_end > valuation_date:
                yf = self.fixed_leg.day_count.year_fraction(accrual_start, accrual_end)
                amount = self.fixed_leg.notional * self.fixed_leg.rate_or_spread * yf
                if self.fixed_leg.pay_receive == PayReceive.PAY:
                    amount = -amount

                cashflows.append(CashFlow(
                    pay_date=accrual_end,
                    amount=amount,
                    currency=self.fixed_leg.currency,
                    accrual_start=accrual_start,
                    accrual_end=accrual_end,
                    is_fixed=True,
                    rate=self.fixed_leg.rate_or_spread
                ))

        # Floating leg cashflows (rates to be determined)
        float_schedule = self.generate_schedule(
            self.trade_date, self.maturity_date, self.floating_leg.frequency
        )

        for accrual_start, accrual_end in float_schedule:
            if accrual_end > valuation_date:
                cashflows.append(CashFlow(
                    pay_date=accrual_end,
                    amount=0,  # To be calculated with forward rates
                    currency=self.floating_leg.currency,
                    accrual_start=accrual_start,
                    accrual_end=accrual_end,
                    is_fixed=False,
                    fixing_date=accrual_start,
                    rate=self.floating_leg.rate_or_spread  # Spread
                ))

        return cashflows

    def mtm(self, valuation_date: date, market_data,
            simulated_rates: dict = None) -> float:
        """
        Calculate MTM using discounted cash flows
        simulated_rates: Dict with simulated curve for future state pricing
        """
        from data.market_data import IRCurve

        if simulated_rates is not None:
            curve = simulated_rates.get(self.currency)
        else:
            curve = market_data.ir_curves.get(self.currency)

        if curve is None:
            raise ValueError(f"No curve found for {self.currency}")

        mtm_value = 0.0

        # Fixed leg PV
        fixed_schedule = self.generate_schedule(
            self.trade_date, self.maturity_date, self.fixed_leg.frequency
        )

        for accrual_start, accrual_end in fixed_schedule:
            if accrual_end > valuation_date:
                t = (accrual_end - valuation_date).days / 365.25
                yf = self.fixed_leg.day_count.year_fraction(accrual_start, accrual_end)
                amount = self.fixed_leg.notional * self.fixed_leg.rate_or_spread * yf
                df = curve.discount_factor(t)

                if self.fixed_leg.pay_receive == PayReceive.RECEIVE:
                    mtm_value += amount * df
                else:
                    mtm_value -= amount * df

        # Floating leg PV
        float_schedule = self.generate_schedule(
            self.trade_date, self.maturity_date, self.floating_leg.frequency
        )

        for accrual_start, accrual_end in float_schedule:
            if accrual_end > valuation_date:
                t_start = max((accrual_start - valuation_date).days / 365.25, 0)
                t_end = (accrual_end - valuation_date).days / 365.25
                yf = self.floating_leg.day_count.year_fraction(accrual_start, accrual_end)

                # Forward rate
                fwd_rate = curve.forward_rate(t_start, t_end)
                amount = self.floating_leg.notional * (fwd_rate + self.floating_leg.rate_or_spread) * yf
                df = curve.discount_factor(t_end)

                if self.floating_leg.pay_receive == PayReceive.RECEIVE:
                    mtm_value += amount * df
                else:
                    mtm_value -= amount * df

        return mtm_value


@dataclass
class FXSwapLeg:
    """FX Swap Leg"""
    currency: str
    notional: float
    pay_receive: PayReceive
    settlement_date: date
    fx_rate: float  # Agreed FX rate for this leg


@dataclass
class FXSwap(Trade):
    """FX Swap (Spot + Forward)"""
    near_leg: FXSwapLeg = None
    far_leg: FXSwapLeg = None
    base_currency: str = "USD"
    quote_currency: str = "EUR"

    def generate_cashflows(self, valuation_date: date) -> List[CashFlow]:
        """Generate FX swap cashflows"""
        cashflows = []

        # Near leg
        if self.near_leg.settlement_date > valuation_date:
            amount = self.near_leg.notional
            if self.near_leg.pay_receive == PayReceive.PAY:
                amount = -amount
            cashflows.append(CashFlow(
                pay_date=self.near_leg.settlement_date,
                amount=amount,
                currency=self.near_leg.currency,
                accrual_start=valuation_date,
                accrual_end=self.near_leg.settlement_date,
                is_fixed=True,
                rate=self.near_leg.fx_rate
            ))

        # Far leg
        if self.far_leg.settlement_date > valuation_date:
            amount = self.far_leg.notional
            if self.far_leg.pay_receive == PayReceive.PAY:
                amount = -amount
            cashflows.append(CashFlow(
                pay_date=self.far_leg.settlement_date,
                amount=amount,
                currency=self.far_leg.currency,
                accrual_start=valuation_date,
                accrual_end=self.far_leg.settlement_date,
                is_fixed=True,
                rate=self.far_leg.fx_rate
            ))

        return cashflows

    def mtm(self, valuation_date: date, market_data,
            simulated_rates: dict = None) -> float:
        """Calculate FX Swap MTM"""
        mtm_value = 0.0

        # Get curves and FX rate
        if simulated_rates is not None:
            base_curve = simulated_rates.get(f"{self.base_currency}_curve")
            quote_curve = simulated_rates.get(f"{self.quote_currency}_curve")
            spot_fx = simulated_rates.get(f"{self.base_currency}{self.quote_currency}",
                                          market_data.get_fx_rate(self.base_currency, self.quote_currency))
        else:
            base_curve = market_data.ir_curves.get(self.base_currency)
            quote_curve = market_data.ir_curves.get(self.quote_currency)
            spot_fx = market_data.get_fx_rate(self.base_currency, self.quote_currency)

        # Value near leg (if still outstanding)
        if self.near_leg.settlement_date > valuation_date:
            t = (self.near_leg.settlement_date - valuation_date).days / 365.25

            if self.near_leg.currency == self.base_currency:
                df = base_curve.discount_factor(t)
                pv = self.near_leg.notional * df
            else:
                df = quote_curve.discount_factor(t)
                pv = self.near_leg.notional * df / spot_fx  # Convert to base currency

            if self.near_leg.pay_receive == PayReceive.PAY:
                mtm_value -= pv
            else:
                mtm_value += pv

        # Value far leg
        if self.far_leg.settlement_date > valuation_date:
            t = (self.far_leg.settlement_date - valuation_date).days / 365.25

            if self.far_leg.currency == self.base_currency:
                df = base_curve.discount_factor(t)
                pv = self.far_leg.notional * df
            else:
                df = quote_curve.discount_factor(t)
                pv = self.far_leg.notional * df / spot_fx

            if self.far_leg.pay_receive == PayReceive.PAY:
                mtm_value -= pv
            else:
                mtm_value += pv

        return mtm_value


@dataclass
class FXForward(Trade):
    """FX Forward Contract"""
    buy_currency: str = "EUR"
    sell_currency: str = "USD"
    buy_amount: float = 0.0
    sell_amount: float = 0.0
    settlement_date: date = None
    forward_rate: float = 0.0

    def generate_cashflows(self, valuation_date: date) -> List[CashFlow]:
        cashflows = []
        if self.settlement_date > valuation_date:
            # Buy leg
            cashflows.append(CashFlow(
                pay_date=self.settlement_date,
                amount=self.buy_amount,
                currency=self.buy_currency,
                accrual_start=valuation_date,
                accrual_end=self.settlement_date,
                is_fixed=True
            ))
            # Sell leg
            cashflows.append(CashFlow(
                pay_date=self.settlement_date,
                amount=-self.sell_amount,
                currency=self.sell_currency,
                accrual_start=valuation_date,
                accrual_end=self.settlement_date,
                is_fixed=True
            ))
        return cashflows

    def mtm(self, valuation_date: date, market_data,
            simulated_rates: dict = None) -> float:
        """Calculate FX Forward MTM in reporting currency (USD assumed)"""
        if self.settlement_date <= valuation_date:
            return 0.0

        t = (self.settlement_date - valuation_date).days / 365.25

        if simulated_rates is not None:
            buy_curve = simulated_rates.get(f"{self.buy_currency}_curve",
                                            market_data.ir_curves[self.buy_currency])
            sell_curve = simulated_rates.get(f"{self.sell_currency}_curve",
                                             market_data.ir_curves[self.sell_currency])
            spot_rate = simulated_rates.get(f"{self.buy_currency}{self.sell_currency}")
            if spot_rate is None:
                spot_rate = market_data.get_fx_rate(self.buy_currency, self.sell_currency)
        else:
            buy_curve = market_data.ir_curves[self.buy_currency]
            sell_curve = market_data.ir_curves[self.sell_currency]
            spot_rate = market_data.get_fx_rate(self.buy_currency, self.sell_currency)

        # PV of what we receive (buy_amount in buy_currency)
        df_buy = buy_curve.discount_factor(t)
        pv_receive = self.buy_amount * df_buy * spot_rate  # Convert to sell currency (USD)

        # PV of what we pay (sell_amount in sell_currency)
        df_sell = sell_curve.discount_factor(t)
        pv_pay = self.sell_amount * df_sell

        return pv_receive - pv_pay


def create_sample_portfolio(valuation_date: date) -> List[Trade]:
    """Create a sample derivatives portfolio"""
    trades = []

    # IRS 1: Receive Fixed USD 5Y
    trades.append(InterestRateSwap(
        trade_id="IRS001",
        counterparty_id="CP001",
        netting_set_id="NS_CP001_CSA1",
        trade_date=valuation_date - timedelta(days=180),
        maturity_date=valuation_date + timedelta(days=5*365),
        currency="USD",
        notional=100_000_000,
        fixed_leg=IRSLeg(
            currency="USD",
            notional=100_000_000,
            pay_receive=PayReceive.RECEIVE,
            is_fixed=True,
            rate_or_spread=0.04,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY360
        ),
        floating_leg=IRSLeg(
            currency="USD",
            notional=100_000_000,
            pay_receive=PayReceive.PAY,
            is_fixed=False,
            rate_or_spread=0.0,  # Flat to SOFR
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT360,
            index="USD-SOFR-3M"
        )
    ))

    # IRS 2: Pay Fixed EUR 7Y
    trades.append(InterestRateSwap(
        trade_id="IRS002",
        counterparty_id="CP001",
        netting_set_id="NS_CP001_CSA1",
        trade_date=valuation_date - timedelta(days=365),
        maturity_date=valuation_date + timedelta(days=7*365),
        currency="EUR",
        notional=80_000_000,
        fixed_leg=IRSLeg(
            currency="EUR",
            notional=80_000_000,
            pay_receive=PayReceive.PAY,
            is_fixed=True,
            rate_or_spread=0.025,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY360
        ),
        floating_leg=IRSLeg(
            currency="EUR",
            notional=80_000_000,
            pay_receive=PayReceive.RECEIVE,
            is_fixed=False,
            rate_or_spread=0.001,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT360,
            index="EUR-EURIBOR-6M"
        )
    ))

    # IRS 3: Receive Fixed USD 3Y with CP002
    trades.append(InterestRateSwap(
        trade_id="IRS003",
        counterparty_id="CP002",
        netting_set_id="NS_CP002_CSA1",
        trade_date=valuation_date - timedelta(days=90),
        maturity_date=valuation_date + timedelta(days=3*365),
        currency="USD",
        notional=50_000_000,
        fixed_leg=IRSLeg(
            currency="USD",
            notional=50_000_000,
            pay_receive=PayReceive.RECEIVE,
            is_fixed=True,
            rate_or_spread=0.045,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY360
        ),
        floating_leg=IRSLeg(
            currency="USD",
            notional=50_000_000,
            pay_receive=PayReceive.PAY,
            is_fixed=False,
            rate_or_spread=0.0,
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT360,
            index="USD-SOFR-3M"
        )
    ))

    # IRS 4: Pay Fixed GBP 10Y
    trades.append(InterestRateSwap(
        trade_id="IRS004",
        counterparty_id="CP003",
        netting_set_id="NS_CP003_CSA1",
        trade_date=valuation_date - timedelta(days=730),
        maturity_date=valuation_date + timedelta(days=10*365),
        currency="GBP",
        notional=60_000_000,
        fixed_leg=IRSLeg(
            currency="GBP",
            notional=60_000_000,
            pay_receive=PayReceive.PAY,
            is_fixed=True,
            rate_or_spread=0.035,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT365
        ),
        floating_leg=IRSLeg(
            currency="GBP",
            notional=60_000_000,
            pay_receive=PayReceive.RECEIVE,
            is_fixed=False,
            rate_or_spread=0.0,
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT365,
            index="GBP-SONIA-3M"
        )
    ))

    # FX Forward 1: Buy EUR sell USD
    trades.append(FXForward(
        trade_id="FXF001",
        counterparty_id="CP001",
        netting_set_id="NS_CP001_CSA1",
        trade_date=valuation_date - timedelta(days=30),
        maturity_date=valuation_date + timedelta(days=365),
        currency="USD",
        notional=50_000_000,
        buy_currency="EUR",
        sell_currency="USD",
        buy_amount=46_000_000,
        sell_amount=50_000_000,
        settlement_date=valuation_date + timedelta(days=365),
        forward_rate=1.0870
    ))

    # FX Forward 2: Buy USD sell JPY
    trades.append(FXForward(
        trade_id="FXF002",
        counterparty_id="CP003",
        netting_set_id="NS_CP003_CSA1",
        trade_date=valuation_date - timedelta(days=60),
        maturity_date=valuation_date + timedelta(days=180),
        currency="USD",
        notional=30_000_000,
        buy_currency="USD",
        sell_currency="JPY",
        buy_amount=30_000_000,
        sell_amount=4_500_000_000,
        settlement_date=valuation_date + timedelta(days=180),
        forward_rate=150.00
    ))

    # FX Forward 3: Buy GBP sell EUR
    trades.append(FXForward(
        trade_id="FXF003",
        counterparty_id="CP002",
        netting_set_id="NS_CP002_CSA1",
        trade_date=valuation_date - timedelta(days=15),
        maturity_date=valuation_date + timedelta(days=90),
        currency="USD",
        notional=25_000_000,
        buy_currency="GBP",
        sell_currency="EUR",
        buy_amount=20_000_000,
        sell_amount=23_200_000,
        settlement_date=valuation_date + timedelta(days=90),
        forward_rate=0.8620
    ))

    return trades

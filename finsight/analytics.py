"""Financial ratio helpers and a rule-based risk screen."""
from __future__ import annotations

import math


def _nan() -> float:
    return float("nan")


def _bad(*values) -> bool:
    return any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values)


class FinancialAnalytics:
    @staticmethod
    def growth(current, previous):
        if _bad(current, previous) or previous == 0:
            return _nan()
        return (current - previous) / abs(previous) * 100

    @staticmethod
    def margin(profit, revenue):
        if _bad(profit, revenue) or not revenue:
            return _nan()
        return profit / revenue * 100

    @staticmethod
    def roe(net_income, equity):
        if _bad(net_income, equity) or not equity:
            return _nan()
        return net_income / equity * 100

    @staticmethod
    def roa(net_income, assets):
        if _bad(net_income, assets) or not assets:
            return _nan()
        return net_income / assets * 100

    @staticmethod
    def debt_to_equity(debt, equity):
        if _bad(debt, equity) or not equity:
            return _nan()
        return debt / equity

    @staticmethod
    def current_ratio(current_assets, current_liabilities):
        if _bad(current_assets, current_liabilities) or not current_liabilities:
            return _nan()
        return current_assets / current_liabilities

    @staticmethod
    def cagr(beginning, ending, years):
        if _bad(beginning, ending, years) or beginning <= 0 or ending < 0 or years <= 0:
            return _nan()
        return ((ending / beginning) ** (1 / years) - 1) * 100

    @staticmethod
    def free_cash_flow(operating_cash_flow, capex):
        if _bad(operating_cash_flow, capex):
            return _nan()
        return operating_cash_flow - capex


class FinancialRiskEngine:
    """Rule-based screen for common red flags (not a credit rating)."""

    def analyze(self, metrics: dict) -> dict:
        def val(key):
            v = metrics.get(key)
            return None if _bad(v) else v

        rg, de, cr, nm = (val(k) for k in ("revenue_growth", "debt_to_equity", "current_ratio", "net_margin"))
        critical, warns = [], []

        if rg is not None:
            if rg < -10:
                critical.append("Severe revenue decline (< -10%)")
            elif rg < 0:
                warns.append("Revenue decline")
        if de is not None:
            if de > 3:
                critical.append("Very high leverage (D/E > 3)")
            elif de > 2:
                warns.append("High leverage (D/E > 2)")
        if cr is not None and cr < 1:
            critical.append("Liquidity pressure (current ratio < 1)")
        if nm is not None and nm < 0:
            critical.append("Negative profitability (net margin < 0)")

        severity = "CRITICAL" if critical else ("WARNING" if warns else "NORMAL")
        return {"severity": severity, "critical": critical, "warnings": warns}

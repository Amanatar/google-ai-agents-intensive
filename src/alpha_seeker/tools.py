"""Quantitative tools shared across Alpha Seeker's offline engine and Google ADK FunctionTools."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd

from alpha_seeker.contracts import (
    BacktestReport,
    ExecutionCostEstimate,
    FactorSnapshot,
    MarketRegimeTelemetry,
    ResearchMandate,
    RiskDecision,
    StrategyHypothesis,
)
from alpha_seeker.data_layer import PointInTimeMarketStore
from alpha_seeker.stats import (
    compute_garman_klass_vol,
    compute_rsi_series,
    evaluate_hypothesis_purged,
)


def tool_analyze_macro_regime(
    store: PointInTimeMarketStore,
    anchor_symbol: str = "SPY",
    defense_symbol: str = "TLT",
    as_of: str = "2023-12-29",
) -> MarketRegimeTelemetry:
    """Compute strictly trailing volatility, drawdown, and equity-bond correlation <= as_of."""
    def_col = "TLT" if defense_symbol in ("CASH_IRX", "TLT_GLD_50_50") else defense_symbol
    syms = [anchor_symbol] if def_col == anchor_symbol else [anchor_symbol, def_col]
    close_w, _, _, _, _ = store.get_panels_as_of(syms, as_of=as_of)

    anchor_c = close_w[anchor_symbol]
    ret = anchor_c.pct_change().dropna()
    vol_21 = float(ret.iloc[-21:].std(ddof=1) * math.sqrt(252.0) * 100.0)
    vol_63 = float(ret.iloc[-63:].std(ddof=1) * math.sqrt(252.0) * 100.0)
    ratio = vol_21 / max(vol_63, 1e-6)

    rolling_peak = anchor_c.iloc[-252:].max()
    dd_pct = float(max(0.0, (1.0 - float(anchor_c.iloc[-1]) / float(rolling_peak)) * 100.0))

    if vol_21 >= 24.0 or dd_pct >= 12.0 or ratio >= 1.35:
        regime = "STRESS"
    elif vol_21 >= 16.0 or dd_pct >= 6.0 or ratio >= 1.12:
        regime = "TRANSITION"
    else:
        regime = "CALM"

    corr_63 = None
    if def_col != anchor_symbol and len(close_w) >= 65:
        r_pair = close_w[[anchor_symbol, def_col]].pct_change().iloc[-63:]
        val = float(r_pair[anchor_symbol].corr(r_pair[def_col]))
        if not math.isnan(val):
            corr_63 = round(val, 4)

    return MarketRegimeTelemetry(
        as_of=str(close_w.index[-1].date()),
        anchor_symbol=anchor_symbol,
        regime_state=regime,
        rf_annual_pct=round(store.get_rf_annual_pct_as_of(as_of), 3),
        realized_vol_21d_pct=round(vol_21, 3),
        realized_vol_63d_pct=round(vol_63, 3),
        vol_ratio_21_63=round(ratio, 3),
        trailing_drawdown_pct=round(dd_pct, 3),
        equity_bond_corr_63d=corr_63,
    )


def tool_compute_factor_snapshots(
    store: PointInTimeMarketStore,
    symbols: List[str],
    as_of: str = "2023-12-29",
) -> List[FactorSnapshot]:
    """Compute causal momentum, Wilder RSI, MACD slope, EWMA vol, and Garman-Klass range vol <= as_of."""
    close_w, high_w, low_w, _, _ = store.get_panels_as_of(symbols, as_of=as_of)
    eff_date = str(close_w.index[-1].date())
    snapshots: List[FactorSnapshot] = []

    for sym in symbols:
        c = close_w[sym]
        h = high_w[sym]
        l = low_w[sym]
        rets = c.pct_change().dropna()
        mom_21 = float((c.iloc[-1] / c.iloc[-22] - 1.0) * 100.0) if len(c) > 22 else 0.0
        mom_63 = float((c.iloc[-1] / c.iloc[-64] - 1.0) * 100.0) if len(c) > 64 else 0.0
        mom_126 = float((c.iloc[-1] / c.iloc[-127] - 1.0) * 100.0) if len(c) > 127 else 0.0

        rsi = float(compute_rsi_series(c, window=14).iloc[-1])
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        sig = macd.ewm(span=9, adjust=False).mean()
        macd_hist_pct = float(((macd.iloc[-1] - sig.iloc[-1]) / max(float(c.iloc[-1]), 1e-6)) * 100.0)

        ewma_vol = float(rets.ewm(span=21, adjust=False).std().iloc[-1] * math.sqrt(252.0) * 100.0)
        gk_vol = float(compute_garman_klass_vol(h, l, c, window=21).iloc[-1] * 100.0)
        sma200 = float(c.iloc[-200:].mean()) if len(c) >= 200 else float(c.mean())

        snapshots.append(
            FactorSnapshot(
                symbol=sym,
                as_of=eff_date,
                last_adj_close=round(float(c.iloc[-1]), 3),
                mom_21d_pct=round(mom_21, 2),
                mom_63d_pct=round(mom_63, 2),
                mom_126d_pct=round(mom_126, 2),
                rsi_14=round(rsi, 2),
                macd_hist_pct=round(macd_hist_pct, 4),
                ewma_vol_ann_pct=round(ewma_vol, 2),
                garman_klass_vol_pct=round(gk_vol, 2),
                trend_above_sma200=bool(float(c.iloc[-1]) > sma200),
            )
        )
    return snapshots


def tool_estimate_execution_costs(
    store: PointInTimeMarketStore,
    symbols: List[str],
    as_of: str = "2023-12-29",
    base_fee_bps: float = 10.0,
) -> ExecutionCostEstimate:
    """Estimate trailing 63d dollar liquidity and cost friction buffer strictly <= as_of."""
    close_w, _, _, vol_w, _ = store.get_panels_as_of(symbols, as_of=as_of)
    eff_date = str(close_w.index[-1].date())
    dollar_vols: Dict[str, float] = {}
    for s in symbols:
        dv = (close_w[s] * vol_w[s]).iloc[-63:].mean() / 1e6
        dollar_vols[s] = round(float(dv), 2)

    min_dv = min(dollar_vols.values()) if dollar_vols else 100.0
    slippage_stress = max(15.0, base_fee_bps + (8.0 if min_dv < 500.0 else 5.0))
    return ExecutionCostEstimate(
        as_of=eff_date,
        per_symbol_avg_dollar_vol_m=dollar_vols,
        estimated_one_way_fee_bps=round(base_fee_bps, 2),
        estimated_slippage_stress_bps=round(slippage_stress, 2),
        recommended_rebalance_buffer=0.03 if min_dv >= 1000.0 else 0.04,
    )


def tool_run_purged_backtest(
    store: PointInTimeMarketStore,
    hypothesis: StrategyHypothesis,
    mandate: ResearchMandate,
    n_trials_cumulative: int,
) -> BacktestReport:
    """A2A Backtester entry point: slices strictly <= val_end so OOS Vault remains completely untouched."""
    val_end = mandate.splits.val_end
    close_tv, _, _, _, rf_tv = store.get_panels_as_of(hypothesis.universe, as_of=val_end)
    def_tv, _, _, _, _ = store.get_panels_as_of(["TLT", "GLD"], as_of=val_end)
    return evaluate_hypothesis_purged(
        hypothesis=hypothesis,
        mandate=mandate,
        close_trainval=close_tv,
        rf_trainval=rf_tv,
        def_trainval=def_tv,
        n_trials_cumulative=n_trials_cumulative,
    )


def tool_evaluate_risk_committee(
    report: BacktestReport,
    mandate: ResearchMandate,
    regime_telemetry=None,
) -> RiskDecision:
    """Adversarial Risk Governor: audits all 5 statistical/drawdown gates and emits structured fixes."""
    failing = [g.gate_name for g in report.gates if not g.passed]
    directives: List[str] = []

    if "VAL_MAX_DRAWDOWN" in failing:
        directives.append("REDUCE_VOL_TARGET_AND_TIGHTEN_DD_BRAKE")
    if "IS_TO_VAL_SHARPE_RETENTION" in failing or "PARAMETER_PLATEAU_STABILITY" in failing:
        directives.append("LENGTHEN_TREND_WINDOWS_OR_SWITCH_FAMILY")
    if "COST_STRESS_30BPS_SURVIVAL" in failing:
        directives.append("INCREASE_REBALANCE_BUFFER_REDUCE_CHURN")
    if "DEFLATED_SHARPE_RATIO" in failing:
        directives.append("SHIFT_TO_PARSIMONIOUS_LOW_TURNOVER_DEFENSE")

    # Detect breakdown of negative stock-bond hedge (inflation/tightening regime <= val_end)
    if (
        failing
        and report.hypothesis.defense_symbol in ("TLT", "TLT_GLD_50_50")
        and regime_telemetry is not None
        and getattr(regime_telemetry, "equity_bond_corr_63d", None) is not None
        and float(regime_telemetry.equity_bond_corr_63d) > 0.15
    ):
        directives.append("SWITCH_DEFENSE_DURATION_TO_TBILLS")

    if not failing:
        rationale = (
            f"APPROVED trial #{report.hypothesis.trial_idx} ({report.hypothesis.family}): "
            f"Val Sharpe={report.validation.excess_sharpe:.3f}, "
            f"Val MaxDD={report.validation.max_drawdown_pct:.2f}% <= {mandate.max_val_drawdown_pct:.1f}%, "
            f"DSR(N={report.n_trials_cumulative})={report.deflated_sharpe_ratio:.3f}, "
            f"30bps Stress Sharpe={report.val_cost_stress_30bps.excess_sharpe:.3f}."
        )
        return RiskDecision(
            trial_idx=report.hypothesis.trial_idx,
            status="APPROVED",
            failing_gates=[],
            refinement_directives=[],
            decision_rationale=rationale,
        )

    rationale = (
        f"REJECTED trial #{report.hypothesis.trial_idx} ({report.hypothesis.family}): "
        f"failed {failing}. Val Sharpe={report.validation.excess_sharpe:.3f}, "
        f"Val MaxDD={report.validation.max_drawdown_pct:.2f}%, DSR={report.deflated_sharpe_ratio:.3f}."
    )
    return RiskDecision(
        trial_idx=report.hypothesis.trial_idx,
        status="REJECTED",
        failing_gates=failing,
        refinement_directives=directives,
        decision_rationale=rationale,
    )


def tool_exit_loop(approved_hypothesis_id: str) -> Dict[str, str]:
    """Signal LoopAgent termination strictly after Adversarial Risk Governor approval."""
    return {
        "status": "approved",
        "hypothesis_id": approved_hypothesis_id,
        "message": f"Hypothesis '{approved_hypothesis_id}' cleared all purged-validation & DSR gates.",
    }

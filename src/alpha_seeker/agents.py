"""Multi-agent workers, trust-region strategy refiner, optional Gemini Strategist, and OOS Vault audit."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import pandas as pd

from alpha_seeker.contracts import (
    BacktestReport,
    ExecutionCostEstimate,
    FactorSnapshot,
    MarketRegimeTelemetry,
    OOSVaultReport,
    ResearchMandate,
    RiskDecision,
    SplitMetrics,
    StrategyFamily,
    StrategyHypothesis,
    SubRegimeBreakdown,
)
from alpha_seeker.data_layer import PointInTimeMarketStore
from alpha_seeker.stats import compute_split_metrics, evaluate_naive_overfit_loop, simulate_hypothesis_causal
from alpha_seeker.tools import (
    tool_analyze_macro_regime,
    tool_compute_factor_snapshots,
    tool_estimate_execution_costs,
)


class ParallelQuantTeam:
    """Runs macro regime, factor snapshot, and liquidity cost workers concurrently."""

    def analyze(
        self,
        store: PointInTimeMarketStore,
        mandate: ResearchMandate,
    ) -> Tuple[MarketRegimeTelemetry, List[FactorSnapshot], ExecutionCostEstimate]:
        anchor = "SPY" if "SPY" in store.available_symbols else mandate.universe[0]
        as_of = mandate.splits.val_end
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_regime = pool.submit(tool_analyze_macro_regime, store, anchor, mandate.defense_symbol, as_of)
            f_factors = pool.submit(tool_compute_factor_snapshots, store, mandate.universe, as_of)
            f_cost = pool.submit(tool_estimate_execution_costs, store, mandate.universe, as_of, mandate.fee_bps)
            return f_regime.result(), f_factors.result(), f_cost.result()


class StrategistAgent:
    """Proposes initial bounded strategy hypothesis from mandate + causal market telemetry."""

    def __init__(self, use_llm_if_available: bool = True) -> None:
        self.use_llm_if_available = use_llm_if_available

    def _gemini_propose_family(
        self,
        mandate: ResearchMandate,
        regime: MarketRegimeTelemetry,
        factors: List[FactorSnapshot],
    ) -> Optional[Tuple[StrategyFamily, str]]:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not (self.use_llm_if_available and api_key):
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                f"Mandate: {mandate.mandate_text}\n"
                f"Universe: {mandate.universe}, TargetVol={mandate.target_vol}, MaxValDD={mandate.max_val_drawdown_pct}%\n"
                f"Regime={regime.regime_state}, Vol21={regime.realized_vol_21d_pct}%, RF={regime.rf_annual_pct}%\n"
                "Choose ONE best strategy family from: "
                "['trend_defensive_allocation', 'dual_momentum_rotation', 'rsi_regime_filter', 'vol_breakout_collar'] "
                "and respond as strict JSON: {\"family\": \"...\", \"rationale\": \"...\"}."
            )
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"),
            )
            parsed = json.loads(resp.text)
            fam = parsed.get("family")
            if fam in (
                "trend_defensive_allocation",
                "dual_momentum_rotation",
                "rsi_regime_filter",
                "vol_breakout_collar",
            ):
                return fam, str(parsed.get("rationale", "Gemini Strategist prior"))
        except Exception:
            return None
        return None

    def propose_initial_hypothesis(
        self,
        mandate: ResearchMandate,
        regime: MarketRegimeTelemetry,
        factors: List[FactorSnapshot],
        cost: ExecutionCostEstimate,
    ) -> StrategyHypothesis:
        llm_choice = self._gemini_propose_family(mandate, regime, factors)
        n_assets = len(mandate.universe)

        if llm_choice is not None:
            family, rationale = llm_choice
        elif n_assets >= 3:
            family = "dual_momentum_rotation"
            rationale = (
                f"Multi-asset universe ({n_assets} assets) under {regime.regime_state} regime: "
                f"start with cross-sectional dual-momentum rotation into top-k positive trend assets + ^IRX/{mandate.defense_symbol} buffer."
            )
        elif regime.regime_state == "STRESS":
            family = "trend_defensive_allocation"
            rationale = "Elevated volatility telemetry favors volatility-targeted trend defense with bond/T-bill rotation."
        else:
            family = "trend_defensive_allocation"
            rationale = "Single/narrow equity sleeve starting with trend-defensive vol targeting prior to verify drawdown bounds."

        # Deliberately start near nominal mandate vol_target so RiskGovernor falsification is nontrivial!
        return StrategyHypothesis(
            hypothesis_id=f"{mandate.mandate_id}_trial_1",
            trial_idx=1,
            family=family,
            universe=list(mandate.universe),
            defense_symbol=mandate.defense_symbol,
            fast_window=15 if n_assets == 1 else 20,
            slow_window=70 if n_assets == 1 else 90,
            vol_lookback=21,
            vol_target=round(min(0.22, mandate.target_vol * 1.25), 3),
            max_gross_weight=1.0,
            drawdown_brake_pct=round(min(18.0, mandate.max_val_drawdown_pct * 0.95), 2),
            cooldown_days=5,
            rebalance_buffer=max(0.05, cost.recommended_rebalance_buffer),
            rsi_window=14,
            rsi_entry_max=72.0,
            defense_allocation_cap=0.30 if mandate.defense_symbol != "CASH_IRX" else 0.0,
            top_k_assets=min(3, max(1, n_assets // 2)),
            rationale=rationale,
        )


class StrategyDevAgent:
    """Trust-region refiner responding cleanly to RiskGovernor rejection directives inside LoopAgent."""

    FAMILY_CYCLE: List[StrategyFamily] = [
        "trend_defensive_allocation",
        "dual_momentum_rotation",
        "vol_breakout_collar",
        "rsi_regime_filter",
    ]

    def refine(
        self,
        prev_report: BacktestReport,
        decision: RiskDecision,
        mandate: ResearchMandate,
    ) -> StrategyHypothesis:
        h = prev_report.hypothesis
        next_idx = h.trial_idx + 1
        data = h.model_dump()
        data["trial_idx"] = next_idx
        data["hypothesis_id"] = f"{mandate.mandate_id}_trial_{next_idx}"

        directives = set(decision.refinement_directives)
        changes: List[str] = []

        if "REDUCE_VOL_TARGET_AND_TIGHTEN_DD_BRAKE" in directives:
            new_vt = max(0.055, round(h.vol_target * 0.78, 3))
            new_dd = max(5.5, round(h.drawdown_brake_pct * 0.80, 2))
            data["vol_target"] = new_vt
            data["drawdown_brake_pct"] = new_dd
            if mandate.defense_symbol != "CASH_IRX":
                data["defense_allocation_cap"] = min(0.55, round(h.defense_allocation_cap + 0.10, 2))
            changes.append(f"vol_target {h.vol_target}->{new_vt}, dd_brake->{new_dd}%")

        if "LENGTHEN_TREND_WINDOWS_OR_SWITCH_FAMILY" in directives:
            new_fast = min(45, h.fast_window + 5)
            new_slow = min(180, h.slow_window + 30)
            data["fast_window"] = new_fast
            data["slow_window"] = new_slow
            # Rotate family ONLY if current family failed Validation Sharpe < 0.25
            if h.trial_idx >= 2 and prev_report.validation.excess_sharpe < 0.25:
                alt_fam: StrategyFamily = "dual_momentum_rotation"
                if alt_fam == h.family:
                    alt_idx = (self.FAMILY_CYCLE.index(h.family) + 1) % len(self.FAMILY_CYCLE)
                    alt_fam = self.FAMILY_CYCLE[alt_idx]
                data["family"] = alt_fam
                changes.append(f"family->{alt_fam}")
            changes.append(f"windows->({new_fast},{new_slow})")

        if "INCREASE_REBALANCE_BUFFER_REDUCE_CHURN" in directives:
            new_buf = min(0.08, round(h.rebalance_buffer + 0.015, 3))
            data["rebalance_buffer"] = new_buf
            data["cooldown_days"] = min(15, h.cooldown_days + 2)
            changes.append(f"buffer->{new_buf}")

        if "SHIFT_TO_PARSIMONIOUS_LOW_TURNOVER_DEFENSE" in directives and not changes:
            data["family"] = "trend_defensive_allocation"
            data["vol_target"] = round(max(0.06, min(mandate.target_vol, h.vol_target * 0.85)), 3)
            data["fast_window"] = 25
            data["slow_window"] = 120
            data["rebalance_buffer"] = 0.04
            changes.append("parsimonious_trend_defense")

        if "SWITCH_DEFENSE_DURATION_TO_TBILLS" in directives and h.defense_symbol in ("TLT", "TLT_GLD_50_50"):
            new_def = "CASH_IRX" if h.defense_symbol == "TLT" else "GLD"
            data["defense_symbol"] = new_def
            if new_def == "CASH_IRX":
                data["defense_allocation_cap"] = 0.0
            changes.append(f"defense->{new_def} (stock-bond corr > 0.15)")

        data["rationale"] = f"Refinement #{next_idx} addressing {decision.failing_gates}: " + ", ".join(changes)
        return StrategyHypothesis(**data)


class OOSVaultEvaluator:
    """Single-shot untouched Out-of-Sample Vault evaluator unlocked ONLY after LoopAgent closes."""

    def evaluate(
        self,
        store: PointInTimeMarketStore,
        mandate: ResearchMandate,
        approved_hypothesis: StrategyHypothesis,
        close_trainval: pd.DataFrame,
        rf_trainval: pd.Series,
        def_trainval: pd.DataFrame,
    ) -> OOSVaultReport:
        full_end = str(store.calendar[-1].date())
        close_all, _, _, _, rf_all = store.get_panels_as_of(mandate.universe, as_of=full_end)
        def_all, _, _, _, _ = store.get_panels_as_of(["TLT", "GLD"], as_of=full_end)

        dates = close_all.index
        val_end_ts = pd.Timestamp(mandate.splits.val_end)
        val_end_pos = int(dates.searchsorted(val_end_ts, side="right")) - 1
        oos_start_pos = min(len(dates) - 1, val_end_pos + mandate.splits.purge_days)
        oos_mask = pd.Series(False, index=dates)
        oos_mask.iloc[oos_start_pos:] = True

        oos_start_str = str(dates[oos_start_pos].date())
        oos_end_str = str(dates[-1].date())

        # 1. Approved guarded policy simulation & cost sweep
        cost_sweep: Dict[str, SplitMetrics] = {}
        guarded_oos: Optional[SplitMetrics] = None
        guarded_sim_default = None
        for fee in (0.0, 5.0, 10.0, 15.0, 30.0):
            sim_f = simulate_hypothesis_causal(
                hypothesis=approved_hypothesis,
                close_w=close_all,
                rf_daily=rf_all,
                def_close_w=def_all,
                fee_bps=fee,
                impact_coeff=mandate.impact_coeff,
            )
            m_f = compute_split_metrics(
                sim_f["net_ret"].loc[oos_mask],
                rf_all,
                sim_f["risky_exp"].loc[oos_mask],
                sim_f["defense_exp"].loc[oos_mask],
                sim_f["turnover"].loc[oos_mask],
                sim_f["cost_paid"].loc[oos_mask],
                f"oos_vault_{int(fee)}bps",
            )
            cost_sweep[f"{int(fee)}_bps"] = m_f
            if abs(fee - mandate.fee_bps) < 1e-6 or (guarded_oos is None and fee == 10.0):
                guarded_oos = m_f
                guarded_sim_default = sim_f

        if guarded_oos is None:
            sim_d = simulate_hypothesis_causal(
                hypothesis=approved_hypothesis,
                close_w=close_all,
                rf_daily=rf_all,
                def_close_w=def_all,
                fee_bps=mandate.fee_bps,
                impact_coeff=mandate.impact_coeff,
            )
            guarded_oos = compute_split_metrics(
                sim_d["net_ret"].loc[oos_mask],
                rf_all,
                sim_d["risky_exp"].loc[oos_mask],
                sim_d["defense_exp"].loc[oos_mask],
                sim_d["turnover"].loc[oos_mask],
                sim_d["cost_paid"].loc[oos_mask],
                f"oos_vault_{mandate.fee_bps}bps",
            )
            guarded_sim_default = sim_d

        # 2. Equal-weight Buy & Hold across mandate universe (net 1x entry fee)
        bh_rets = close_all[mandate.universe].pct_change().fillna(0.0).mean(axis=1)
        bh_oos = compute_split_metrics(
            bh_rets.loc[oos_mask],
            rf_all,
            pd.Series(1.0, index=dates).loc[oos_mask],
            pd.Series(0.0, index=dates).loc[oos_mask],
            pd.Series(0.0, index=dates).loc[oos_mask],
            pd.Series(0.0, index=dates).loc[oos_mask],
            "oos_buy_and_hold",
        )

        # 3. Naive unguarded IS-overfit loop baseline (proves value of DSR + Purged Val)
        naive_h = evaluate_naive_overfit_loop(mandate, close_trainval, rf_trainval, def_trainval)
        naive_sim = simulate_hypothesis_causal(
            hypothesis=naive_h,
            close_w=close_all,
            rf_daily=rf_all,
            def_close_w=def_all,
            fee_bps=mandate.fee_bps,
            impact_coeff=mandate.impact_coeff,
        )
        naive_oos = compute_split_metrics(
            naive_sim["net_ret"].loc[oos_mask],
            rf_all,
            naive_sim["risky_exp"].loc[oos_mask],
            naive_sim["defense_exp"].loc[oos_mask],
            naive_sim["turnover"].loc[oos_mask],
            naive_sim["cost_paid"].loc[oos_mask],
            "oos_naive_overfit_loop",
        )

        # 4. Macro Sub-Regime Breakdown across locked OOS (2024 Expansion vs 2025-2026 Vol Regime)
        sub_regimes: List[SubRegimeBreakdown] = []
        windows = [
            ("2024_Expansion", oos_start_str, "2024-12-31"),
            ("2025_2026_Vol_Regime", "2025-01-02", oos_end_str),
        ]
        assert guarded_sim_default is not None
        for label, s_dt, e_dt in windows:
            sub_mask = oos_mask & (dates >= pd.Timestamp(s_dt)) & (dates <= pd.Timestamp(e_dt))
            if int(sub_mask.sum()) >= 20:
                gm = compute_split_metrics(
                    guarded_sim_default["net_ret"].loc[sub_mask],
                    rf_all,
                    guarded_sim_default["risky_exp"].loc[sub_mask],
                    guarded_sim_default["defense_exp"].loc[sub_mask],
                    guarded_sim_default["turnover"].loc[sub_mask],
                    guarded_sim_default["cost_paid"].loc[sub_mask],
                    label,
                )
                bm = compute_split_metrics(
                    bh_rets.loc[sub_mask],
                    rf_all,
                    pd.Series(1.0, index=dates).loc[sub_mask],
                    pd.Series(0.0, index=dates).loc[sub_mask],
                    pd.Series(0.0, index=dates).loc[sub_mask],
                    pd.Series(0.0, index=dates).loc[sub_mask],
                    f"{label}_bh",
                )
                sub_regimes.append(
                    SubRegimeBreakdown(
                        regime_label=label,
                        start_date=gm.start_date,
                        end_date=gm.end_date,
                        trading_days=gm.trading_days,
                        strategy_return_pct=gm.total_return_pct,
                        strategy_sharpe=gm.excess_sharpe,
                        strategy_max_dd_pct=gm.max_drawdown_pct,
                        benchmark_return_pct=bm.total_return_pct,
                        benchmark_sharpe=bm.excess_sharpe,
                        benchmark_max_dd_pct=bm.max_drawdown_pct,
                    )
                )

        dd_red = 0.0
        if bh_oos.max_drawdown_pct > 0:
            dd_red = round((1.0 - guarded_oos.max_drawdown_pct / bh_oos.max_drawdown_pct) * 100.0, 2)

        return OOSVaultReport(
            oos_start=oos_start_str,
            oos_end=oos_end_str,
            trading_days=int(oos_mask.sum()),
            guarded_policy_metrics=guarded_oos,
            buy_and_hold_metrics=bh_oos,
            naive_overfit_metrics=naive_oos,
            naive_overfit_hypothesis_id=naive_h.hypothesis_id,
            cost_sweep=cost_sweep,
            sub_regimes=sub_regimes,
            max_dd_reduction_vs_bh_pct=dd_red,
            sharpe_delta_vs_naive=round(guarded_oos.excess_sharpe - naive_oos.excess_sharpe, 4),
        )

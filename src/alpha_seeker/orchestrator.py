"""End-to-end Sequential -> Parallel -> Falsification Loop -> Locked OOS Vault orchestrator."""

from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from alpha_seeker.agents import (
    OOSVaultEvaluator,
    ParallelQuantTeam,
    StrategistAgent,
    StrategyDevAgent,
)
from alpha_seeker.contracts import (
    AgentTraceEvent,
    AlphaSeekerRunResult,
    BacktestReport,
    ResearchMandate,
    RiskDecision,
    StrategyHypothesis,
)
from alpha_seeker.data_layer import PointInTimeMarketStore
from alpha_seeker.tools import (
    tool_evaluate_risk_committee,
    tool_exit_loop,
    tool_run_purged_backtest,
)


def _hash_payload(obj) -> str:
    if hasattr(obj, "model_dump"):
        raw = json.dumps(obj.model_dump(), sort_keys=True, default=str)
    else:
        raw = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class AlphaSeekerOrchestrator:
    """Coordinates Alpha Seeker's multi-agent synthesis, DSR falsification loop, and locked OOS evaluation."""

    def __init__(
        self,
        store: Optional[PointInTimeMarketStore] = None,
        use_llm_if_available: bool = True,
    ) -> None:
        self.store = store if store is not None else PointInTimeMarketStore()
        self.quant_team = ParallelQuantTeam()
        self.strategist = StrategistAgent(use_llm_if_available=use_llm_if_available)
        self.dev_agent = StrategyDevAgent()
        self.oos_evaluator = OOSVaultEvaluator()

    def run(self, mandate: ResearchMandate) -> AlphaSeekerRunResult:
        trace: List[AgentTraceEvent] = []

        # Stage 1 & 2: Parallel Quantitative Reconnaissance (strictly <= val_end)
        regime, factors, cost_est = self.quant_team.analyze(self.store, mandate)
        trace.append(
            AgentTraceEvent(
                stage="PARALLEL_RECONNAISSANCE",
                agent_name="ParallelQuantTeam",
                status="COMPLETED",
                summary=f"Regime={regime.regime_state}, Vol21={regime.realized_vol_21d_pct}%, RF={regime.rf_annual_pct}%",
                payload_sha256=_hash_payload(regime),
            )
        )

        # Stage 1B: Strategist proposes bounded prior hypothesis
        current_h = self.strategist.propose_initial_hypothesis(mandate, regime, factors, cost_est)
        trace.append(
            AgentTraceEvent(
                stage="STRATEGIST_PRIOR",
                agent_name="StrategistAgent",
                trial_idx=1,
                status="PROPOSED",
                summary=f"Proposed {current_h.family} ({current_h.hypothesis_id}, vol_target={current_h.vol_target})",
                payload_sha256=_hash_payload(current_h),
            )
        )

        # Stage 3: Iterative Research & Adversarial Falsification Loop
        trial_history: List[BacktestReport] = []
        risk_decisions: List[RiskDecision] = []
        approved_h: Optional[StrategyHypothesis] = None
        best_fallback_report: Optional[BacktestReport] = None

        for trial_idx in range(1, mandate.max_trials + 1):
            report = tool_run_purged_backtest(
                store=self.store,
                hypothesis=current_h,
                mandate=mandate,
                n_trials_cumulative=trial_idx,
            )
            trial_history.append(report)
            if best_fallback_report is None or (
                report.validation.excess_sharpe - 0.05 * report.validation.max_drawdown_pct
                > best_fallback_report.validation.excess_sharpe - 0.05 * best_fallback_report.validation.max_drawdown_pct
            ):
                best_fallback_report = report

            trace.append(
                AgentTraceEvent(
                    stage="BACKTEST_EVALUATION",
                    agent_name="A2ABacktester",
                    trial_idx=trial_idx,
                    status="EVALUATED",
                    summary=(
                        f"IS Sharpe={report.in_sample.excess_sharpe:.3f}, "
                        f"Val Sharpe={report.validation.excess_sharpe:.3f}, "
                        f"Val DD={report.validation.max_drawdown_pct:.2f}%, DSR={report.deflated_sharpe_ratio:.3f}"
                    ),
                    payload_sha256=_hash_payload(report.validation),
                )
            )

            decision = tool_evaluate_risk_committee(report, mandate, regime_telemetry=regime)
            risk_decisions.append(decision)
            trace.append(
                AgentTraceEvent(
                    stage="ADVERSARIAL_RISK_GATE",
                    agent_name="RiskGovernorAgent",
                    trial_idx=trial_idx,
                    status=decision.status,
                    summary=decision.decision_rationale,
                    payload_sha256=_hash_payload(decision),
                )
            )

            if decision.status == "APPROVED":
                exit_msg = tool_exit_loop(current_h.hypothesis_id)
                approved_h = current_h
                trace.append(
                    AgentTraceEvent(
                        stage="LOOP_EXIT",
                        agent_name="ApprovalGate",
                        trial_idx=trial_idx,
                        status="EXITED",
                        summary=exit_msg["message"],
                        payload_sha256=_hash_payload(exit_msg),
                    )
                )
                break

            if trial_idx < mandate.max_trials:
                current_h = self.dev_agent.refine(report, decision, mandate)
                trace.append(
                    AgentTraceEvent(
                        stage="TRUST_REGION_REFINEMENT",
                        agent_name="StrategyDevAgent",
                        trial_idx=trial_idx + 1,
                        status="REFINED",
                        summary=current_h.rationale,
                        payload_sha256=_hash_payload(current_h),
                    )
                )

        if approved_h is not None:
            final_status = "APPROVED"
            selected_h = approved_h
        else:
            final_status = "FALLBACK_SAFE_DEFENSIVE"
            assert best_fallback_report is not None
            # Defensive capital-preservation fallback when no trial clears all strict gates
            fb_data = best_fallback_report.hypothesis.model_dump()
            fb_data["hypothesis_id"] = f"{mandate.mandate_id}_fallback_defensive"
            fb_data["vol_target"] = round(min(0.08, mandate.target_vol * 0.75), 3)
            fb_data["drawdown_brake_pct"] = round(min(7.5, mandate.max_val_drawdown_pct * 0.65), 2)
            selected_h = StrategyHypothesis(**fb_data)

        # Stage 4: Single-Shot Sealed Out-of-Sample Vault Audit
        close_tv, _, _, _, rf_tv = self.store.get_panels_as_of(mandate.universe, as_of=mandate.splits.val_end)
        def_tv, _, _, _, _ = self.store.get_panels_as_of(["TLT", "GLD"], as_of=mandate.splits.val_end)
        oos_report = self.oos_evaluator.evaluate(
            store=self.store,
            mandate=mandate,
            approved_hypothesis=selected_h,
            close_trainval=close_tv,
            rf_trainval=rf_tv,
            def_trainval=def_tv,
        )
        trace.append(
            AgentTraceEvent(
                stage="OOS_VAULT_UNSEAL",
                agent_name="OOSVaultEvaluator",
                trial_idx=selected_h.trial_idx,
                status="VERIFIED",
                summary=(
                    f"Locked OOS ({oos_report.oos_start}..{oos_report.oos_end}): "
                    f"Guarded Sharpe={oos_report.guarded_policy_metrics.excess_sharpe:.3f} vs "
                    f"Naive Loop={oos_report.naive_overfit_metrics.excess_sharpe:.3f}, "
                    f"MaxDD={oos_report.guarded_policy_metrics.max_drawdown_pct:.2f}% "
                    f"(-{oos_report.max_dd_reduction_vs_bh_pct:.1f}% vs B&H)"
                ),
                payload_sha256=_hash_payload(oos_report.guarded_policy_metrics),
            )
        )

        return AlphaSeekerRunResult(
            mandate=mandate,
            regime_telemetry=regime,
            factor_snapshots=factors,
            cost_estimate=cost_est,
            trial_history=trial_history,
            risk_decisions=risk_decisions,
            final_status=final_status,
            approved_hypothesis=selected_h,
            oos_vault_report=oos_report,
            trace_log=trace,
        )

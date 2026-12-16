"""Comprehensive empirical, causality, statistical, and A2A HTTP tests for Alpha Seeker v2.0."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from alpha_seeker import (
    AlphaSeekerOrchestrator,
    LookaheadViolationError,
    PointInTimeMarketStore,
    ResearchMandate,
    StrategyHypothesis,
)
from alpha_seeker.adk_a2a import build_adk_agents, create_a2a_backtester_app, is_google_adk_available
from alpha_seeker.stats import compute_psr_and_dsr, evaluate_hypothesis_purged
from alpha_seeker.tools import (
    tool_analyze_macro_regime,
    tool_compute_factor_snapshots,
)


@pytest.fixture(scope="module")
def store() -> PointInTimeMarketStore:
    return PointInTimeMarketStore(verify_checksum=True)


def test_cached_dataset_integrity_and_universe(store: PointInTimeMarketStore):
    assert len(store.available_symbols) == 11
    for expected in ("SPY", "QQQ", "TLT", "GLD", "AAPL", "MSFT", "NVDA"):
        assert expected in store.available_symbols
    assert len(store.calendar) >= 2200


def test_point_in_time_causality_and_perturbation_invariance(store: PointInTimeMarketStore):
    with pytest.raises(LookaheadViolationError):
        store.slice_symbol_as_of("SPY", "2010-01-01")

    cutoff = "2022-06-15"
    assert store.verify_causal_invariance(
        lambda s, dt: tool_analyze_macro_regime(s, "SPY", "TLT", as_of=dt),
        cutoff=cutoff,
    ), "Macro regime tool leaked post-cutoff future observations!"

    assert store.verify_causal_invariance(
        lambda s, dt: tool_compute_factor_snapshots(s, ["SPY", "QQQ", "TLT", "GLD"], as_of=dt),
        cutoff=cutoff,
    ), "Factor snapshot tool leaked post-cutoff future observations!"


def test_deflated_sharpe_penalizes_loop_multiplicity():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=400, freq="B")
    ret = pd.Series(0.0005 + rng.normal(0.0, 0.009, size=len(idx)), index=idx)
    rf = pd.Series(0.04 / 252.0, index=idx)

    psr1, dsr1 = compute_psr_and_dsr(ret, rf, n_trials=1)
    _, dsr3 = compute_psr_and_dsr(ret, rf, n_trials=3)
    _, dsr10 = compute_psr_and_dsr(ret, rf, n_trials=10)
    assert abs(psr1 - dsr1) < 1e-6
    assert dsr1 > dsr3 > dsr10


def test_purged_backtest_rejects_oos_leak_and_preserves_cost_order(store: PointInTimeMarketStore):
    mandate = ResearchMandate(
        mandate_id="test_leak_guard",
        mandate_text="Verify strict OOS split isolation and slippage degradation.",
        universe=["QQQ"],
        defense_symbol="TLT_GLD_50_50",
    )
    hyp = StrategyHypothesis(
        hypothesis_id="h_qqq",
        trial_idx=1,
        family="trend_defensive_allocation",
        universe=["QQQ"],
        defense_symbol="TLT_GLD_50_50",
    )
    # Passing full 2026 close matrix to evaluate_hypothesis_purged must fail explicitly
    full_close, _, _, _, full_rf = store.get_panels_as_of(["QQQ"], as_of="2026-10-30")
    full_def, _, _, _, _ = store.get_panels_as_of(["TLT", "GLD"], as_of="2026-10-30")
    with pytest.raises(ValueError, match="val_end"):
        evaluate_hypothesis_purged(hyp, mandate, full_close, full_rf, full_def, n_trials_cumulative=1)

    close_tv, _, _, _, rf_tv = store.get_panels_as_of(["QQQ"], as_of=mandate.splits.val_end)
    def_tv, _, _, _, _ = store.get_panels_as_of(["TLT", "GLD"], as_of=mandate.splits.val_end)
    rep = evaluate_hypothesis_purged(hyp, mandate, close_tv, rf_tv, def_tv, n_trials_cumulative=1)
    assert rep.validation.excess_sharpe >= rep.val_cost_stress_30bps.excess_sharpe


def test_orchestrator_end_to_end_approval_and_abstention(store: PointInTimeMarketStore):
    orch = AlphaSeekerOrchestrator(store=store, use_llm_if_available=False)

    # 1. QQQ mandate should verify and approve cleanly with lower OOS drawdown than B&H
    qqq_m = ResearchMandate(
        mandate_id="qqq_test",
        mandate_text="QQQ adaptive convexity guard mandate.",
        universe=["QQQ"],
        defense_symbol="TLT_GLD_50_50",
        max_val_drawdown_pct=12.0,
        target_vol=0.10,
    )
    res_qqq = orch.run(qqq_m)
    assert res_qqq.final_status == "APPROVED"
    assert res_qqq.oos_vault_report.max_dd_reduction_vs_bh_pct > 40.0
    assert len(res_qqq.trace_log) >= 4
    assert all(len(ev.payload_sha256) == 16 for ev in res_qqq.trace_log)

    # 2. SPY+TLT should detect stock-bond correlation breakdown (> 0.15), switch defense to CASH_IRX,
    #    and abstain cleanly via FALLBACK_SAFE_DEFENSIVE when DSR threshold is not met
    spy_m = ResearchMandate(
        mandate_id="spy_test",
        mandate_text="SPY core defensive trend mandate with TLT.",
        universe=["SPY"],
        defense_symbol="TLT",
        max_val_drawdown_pct=10.0,
        target_vol=0.09,
    )
    res_spy = orch.run(spy_m)
    assert res_spy.regime_telemetry.equity_bond_corr_63d is not None
    assert res_spy.regime_telemetry.equity_bond_corr_63d > 0.15
    assert any(
        "SWITCH_DEFENSE_DURATION_TO_TBILLS" in d.refinement_directives
        for d in res_spy.risk_decisions
    )
    assert res_spy.final_status == "FALLBACK_SAFE_DEFENSIVE"
    assert res_spy.oos_vault_report.guarded_policy_metrics.max_drawdown_pct < 10.0


def test_a2a_http_service_and_optional_adk_graph(store: PointInTimeMarketStore):
    app = create_a2a_backtester_app(store=store)
    client = TestClient(app)

    card_resp = client.get("/.well-known/agent-card.json")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["name"] == "AlphaSeekerPurgedBacktester"
    assert card["skills"][0]["id"] == "purged_walkforward_backtest"

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["symbols"] == 11

    mandate = ResearchMandate(
        mandate_id="a2a_smoke",
        mandate_text="A2A microservice purged evaluation test.",
        universe=["QQQ"],
        defense_symbol="TLT_GLD_50_50",
    )
    hyp = StrategyHypothesis(
        hypothesis_id="a2a_hyp_1",
        trial_idx=1,
        family="trend_defensive_allocation",
        universe=["QQQ"],
        defense_symbol="TLT_GLD_50_50",
    )
    bt_resp = client.post(
        "/a2a/backtest",
        json={
            "hypothesis": hyp.model_dump(),
            "mandate": mandate.model_dump(),
            "n_trials_cumulative": 1,
        },
    )
    assert bt_resp.status_code == 200
    body = bt_resp.json()
    assert body["decision"]["status"] == "APPROVED"
    assert body["report"]["deflated_sharpe_ratio"] > 0.70

    bad_resp = client.post("/a2a/backtest", json={"invalid": True})
    assert bad_resp.status_code == 422

    # When google-adk is installed (e.g. GitHub Actions CI & full environments), verify real graph assembly
    if is_google_adk_available():
        graph = build_adk_agents(store=store)
        assert graph["root_agent"].name == "AlphaSeekerResearchPipeline"
        assert graph["quant_team"].name == "ParallelQuantTeam"
        assert graph["falsification_loop"].name == "AdversarialFalsificationLoop"

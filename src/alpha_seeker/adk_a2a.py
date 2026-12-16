"""Google ADK multi-agent topology and A2A HTTP microservice adapter for Alpha Seeker v2.0.

Provides:
1. `build_adk_root_agent(...)`: Builds the authentic Google ADK
   `SequentialAgent -> ParallelAgent -> LoopAgent(SequentialAgent) + RemoteA2aAgent` tree
   using Alpha Seeker's strict Point-in-Time tools when `google-adk` is installed.
2. `create_a2a_backtester_app(...)`: Starlette A2A-compatible HTTP microservice exposing
   `/.well-known/agent-card.json`, `/health`, and `POST /a2a/backtest` (and upgrading cleanly
   to `google.adk.a2a.utils.agent_to_a2a.to_a2a` when launched in full ADK mode).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from alpha_seeker.contracts import ResearchMandate, StrategyHypothesis
from alpha_seeker.data_layer import PointInTimeMarketStore
from alpha_seeker.tools import (
    tool_analyze_macro_regime,
    tool_compute_factor_snapshots,
    tool_estimate_execution_costs,
    tool_evaluate_risk_committee,
    tool_exit_loop,
    tool_run_purged_backtest,
)


def is_google_adk_available() -> bool:
    """Return True if google-adk SDK is importable in the current environment."""
    try:
        import google.adk  # noqa: F401
        return True
    except ImportError:
        return False


def get_a2a_agent_card(base_url: str = "http://127.0.0.1:8001") -> Dict[str, Any]:
    """Build standard A2A /.well-known/agent-card.json metadata for BacktesterAgent."""
    return {
        "name": "AlphaSeekerPurgedBacktester",
        "description": (
            "Point-in-time quantitative backtester evaluating strategies strictly on "
            "In-Sample + Purged Validation (<= val_end) with Bailey-Lopez de Prado "
            "Deflated Sharpe Ratio, 30 bps cost stress, and neighbor sensitivity plateaus."
        ),
        "url": base_url,
        "version": "2.0.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "purged_walkforward_backtest",
                "name": "Purged Walk-Forward & DSR Evaluation",
                "description": (
                    "Simulates a StrategyHypothesis causally with ^IRX cash carry, slippage, "
                    "and returns SplitMetrics, DSR(N_trials), Plateau Retention, and RiskDecision."
                ),
            }
        ],
    }


def create_a2a_backtester_app(store: Optional[PointInTimeMarketStore] = None) -> Starlette:
    """Create lightweight A2A HTTP microservice backed by the PIT market store."""
    pit_store = store if store is not None else PointInTimeMarketStore()

    async def agent_card(request: Request) -> JSONResponse:
        base = str(request.base_url).rstrip("/")
        return JSONResponse(get_a2a_agent_card(base_url=base))

    async def health(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "alpha-seeker-backtester-a2a",
                "symbols": len(pit_store.available_symbols),
                "trading_days": len(pit_store.calendar),
                "google_adk_installed": is_google_adk_available(),
            }
        )

    async def backtest_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            hypothesis = StrategyHypothesis(**payload["hypothesis"])
            mandate = ResearchMandate(**payload["mandate"])
            n_trials = int(payload.get("n_trials_cumulative", hypothesis.trial_idx))
        except Exception as exc:
            return JSONResponse({"error": f"Invalid A2A payload: {exc}"}, status_code=422)

        report = tool_run_purged_backtest(
            store=pit_store,
            hypothesis=hypothesis,
            mandate=mandate,
            n_trials_cumulative=n_trials,
        )
        decision = tool_evaluate_risk_committee(report=report, mandate=mandate)
        return JSONResponse(
            {
                "report": report.model_dump(),
                "decision": decision.model_dump(),
            }
        )

    return Starlette(
        debug=False,
        routes=[
            Route("/.well-known/agent-card.json", agent_card, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/a2a/backtest", backtest_endpoint, methods=["POST"]),
        ],
    )


def build_adk_agents(
    store: Optional[PointInTimeMarketStore] = None,
    model_name: str = "gemini-2.5-flash",
    backtester_a2a_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble real Google ADK LlmAgent / ParallelAgent / LoopAgent / SequentialAgent graph.

    Requires `google-adk` and `google-genai` (listed in `requirements.txt`). Raises a clear
    ImportError if `google-adk` is absent in minimal offline environments.
    """
    from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
    from google.adk.models.google_llm import Gemini
    from google.adk.tools import FunctionTool
    from google.genai import types

    pit_store = store if store is not None else PointInTimeMarketStore()
    retry_config = types.HttpRetryOptions(
        attempts=5,
        exp_base=2,
        initial_delay=1,
        http_status_codes=[429, 500, 503, 504],
    )
    model = Gemini(model=model_name, retry_options=retry_config)

    # Wrap PIT tools as pure typed ADK FunctionTools with JSON-safe primitives
    def adk_macro_regime(anchor_symbol: str = "SPY", defense_symbol: str = "TLT", as_of: str = "2023-12-29") -> dict:
        """Analyze causal trailing market volatility regime, ^IRX risk-free yield, and correlation."""
        return tool_analyze_macro_regime(pit_store, anchor_symbol, defense_symbol, as_of).model_dump()

    def adk_factor_snapshot(symbols_csv: str, as_of: str = "2023-12-29") -> dict:
        """Compute causal momentum, RSI-14, MACD, EWMA vol, and Garman-Klass range vol for comma-separated tickers."""
        syms = [s.strip().upper() for s in symbols_csv.split(",") if s.strip()]
        snaps = tool_compute_factor_snapshots(pit_store, syms, as_of)
        return {"snapshots": [s.model_dump() for s in snaps]}

    def adk_execution_cost(symbols_csv: str, as_of: str = "2023-12-29", base_fee_bps: float = 10.0) -> dict:
        """Estimate dollar-volume liquidity and recommended rebalance hysteresis buffer."""
        syms = [s.strip().upper() for s in symbols_csv.split(",") if s.strip()]
        return tool_estimate_execution_costs(pit_store, syms, as_of, base_fee_bps).model_dump()

    def adk_purged_backtest(
        hypothesis_json: str,
        mandate_json: str,
        n_trials_cumulative: int = 1,
    ) -> dict:
        """Run isolated In-Sample + Purged Validation + Bailey-Lopez de Prado DSR + 30bps stress backtest."""
        hyp = StrategyHypothesis(**json.loads(hypothesis_json))
        mnd = ResearchMandate(**json.loads(mandate_json))
        rep = tool_run_purged_backtest(pit_store, hyp, mnd, n_trials_cumulative)
        dec = tool_evaluate_risk_committee(rep, mnd)
        return {"report": rep.model_dump(), "decision": dec.model_dump()}

    def adk_exit_loop(approved_hypothesis_id: str) -> dict:
        """Exit the LoopAgent ONLY when RiskGovernor returns status == APPROVED."""
        return tool_exit_loop(approved_hypothesis_id)

    strategist = LlmAgent(
        model=model,
        name="Strategist",
        instruction=(
            "Translate the investment mandate into a structured universe ticker list and initial "
            "bounded StrategyHypothesis family ('trend_defensive_allocation', 'dual_momentum_rotation', "
            "'rsi_regime_filter', or 'vol_breakout_collar'). Never invent market numbers."
        ),
        output_key="mandate_brief",
    )

    macro_worker = LlmAgent(
        model=model,
        name="MacroRegimeWorker",
        instruction="Call adk_macro_regime strictly <= val_end for the requested anchor symbol and defense instrument.",
        tools=[FunctionTool(adk_macro_regime)],
        output_key="macro_regime",
    )
    factor_worker = LlmAgent(
        model=model,
        name="FactorSignalWorker",
        instruction="Call adk_factor_snapshot strictly <= val_end across the mandate universe.",
        tools=[FunctionTool(adk_factor_snapshot)],
        output_key="factor_snapshots",
    )
    cost_worker = LlmAgent(
        model=model,
        name="MicrostructureCostWorker",
        instruction="Call adk_execution_cost to obtain liquidity bounds and hysteresis buffer guidance.",
        tools=[FunctionTool(adk_execution_cost)],
        output_key="cost_estimate",
    )

    quant_team = ParallelAgent(
        name="ParallelQuantTeam",
        sub_agents=[macro_worker, factor_worker, cost_worker],
    )

    sub_agents_dev: List[Any] = []
    if backtester_a2a_url:
        from google.adk.agents.remote_a2a_agent import AGENT_CARD_WELL_KNOWN_PATH, RemoteA2aAgent

        remote_bt = RemoteA2aAgent(
            name="RemotePurgedBacktester",
            description="A2A microservice evaluating purged validation, DSR(N), and cost stress.",
            agent_card=f"{backtester_a2a_url.rstrip('/')}{AGENT_CARD_WELL_KNOWN_PATH}",
        )
        sub_agents_dev.append(remote_bt)

    strategy_dev = LlmAgent(
        model=model,
        name="StrategyDev",
        instruction=(
            "Construct or refine a bounded StrategyHypothesis JSON payload and invoke adk_purged_backtest "
            "(passing cumulative loop trial count N so Deflated Sharpe Ratio penalizes multiple testing). "
            "Respect prior rejection directives by lowering vol_target, smoothing lookback windows, or raising rebalance_buffer."
        ),
        tools=[FunctionTool(adk_purged_backtest)],
        sub_agents=sub_agents_dev,
        output_key="latest_backtest",
    )

    risk_governor = LlmAgent(
        model=model,
        name="RiskGovernor",
        instruction=(
            "Inspect `latest_backtest.decision`. Only output 'APPROVED' when ALL five gates pass "
            "(Val MaxDD, IS/Val retention, DSR(N), Parameter Plateau Stability, and 30bps Cost Stress). "
            "Otherwise emit 'REJECTED' with the exact failing gates."
        ),
        output_key="risk_verdict",
    )

    approval_gate = LlmAgent(
        model=model,
        name="ApprovalCheck",
        instruction=(
            "If `risk_verdict` is APPROVED, call adk_exit_loop with the approved hypothesis_id. "
            "Otherwise output a structured refinement summary so LoopAgent continues."
        ),
        tools=[FunctionTool(adk_exit_loop)],
    )

    falsification_loop = LoopAgent(
        name="AdversarialFalsificationLoop",
        sub_agents=[strategy_dev, risk_governor, approval_gate],
        max_iterations=5,
    )

    root_agent = SequentialAgent(
        name="AlphaSeekerResearchPipeline",
        sub_agents=[strategist, quant_team, falsification_loop],
    )

    return {
        "root_agent": root_agent,
        "quant_team": quant_team,
        "falsification_loop": falsification_loop,
        "model": model_name,
    }


a2a_http_app = create_a2a_backtester_app()

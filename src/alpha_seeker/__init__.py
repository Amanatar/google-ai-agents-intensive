"""Alpha Seeker v2.0 — Causal Multi-Agent Strategy Synthesis & Adversarial Falsification."""

from alpha_seeker.contracts import (
    AgentTraceEvent,
    AlphaSeekerRunResult,
    BacktestReport,
    ExecutionCostEstimate,
    FactorSnapshot,
    GateCheck,
    MarketRegimeTelemetry,
    OOSVaultReport,
    ResearchMandate,
    RiskDecision,
    SplitBoundaries,
    SplitMetrics,
    StrategyHypothesis,
)
from alpha_seeker.data_layer import LookaheadViolationError, PointInTimeMarketStore
from alpha_seeker.orchestrator import AlphaSeekerOrchestrator

__all__ = [
    "AgentTraceEvent",
    "AlphaSeekerOrchestrator",
    "AlphaSeekerRunResult",
    "BacktestReport",
    "ExecutionCostEstimate",
    "FactorSnapshot",
    "GateCheck",
    "LookaheadViolationError",
    "MarketRegimeTelemetry",
    "OOSVaultReport",
    "PointInTimeMarketStore",
    "ResearchMandate",
    "RiskDecision",
    "SplitBoundaries",
    "SplitMetrics",
    "StrategyHypothesis",
]

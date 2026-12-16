# Alpha Seeker v2.0 — Causal Multi-Agent Strategy Synthesis & Adversarial Falsification

<div align="center">

[![CI Verified](https://github.com/Amanatar/google-ai-agents-intensive/actions/workflows/ci-verify.yml/badge.svg)](https://github.com/Amanatar/google-ai-agents-intensive/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Google ADK](https://img.shields.io/badge/Google-Agent_Development_Kit-4285F4?logo=google&logoColor=white)](https://github.com/google/agent-development-kit)
[![Pydantic v2](https://img.shields.io/badge/Contracts-Pydantic_v2-05998B.svg)](https://docs.pydantic.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

**Alpha Seeker v2.0** upgrades the original *Google AI Agents Intensive* Kaggle capstone notebooks into a modular, deterministic **Google ADK + A2A multi-agent quantitative research & falsification engine** benchmarked across **24,420 asset-days** (`11` US ETFs & mega-cap equities, `2018-01-02` to `2026-10-30`) with real 13-week US Treasury (`^IRX`) risk-free carry and square-root slippage stress.

---

## Why Naive Multi-Agent Trading Loops Fail (And How v2.0 Solves It)

Standard LLM `LoopAgent` trading demos iterate on the **same historical slice** until a rule satisfies a drawdown threshold. In quantitative finance, iterating inside a feedback loop without multiplicity adjustments induces silent data-mining overfitting. Alpha Seeker v2.0 enforces five empirical defenses:

1. **Strict Point-in-Time ($\mathcal{F}_t$) Memory ([`src/alpha_seeker/data_layer.py`](src/alpha_seeker/data_layer.py)):**
   All macro, technical, and liquidity tools physically truncate market panels `<= as_of` and raise `LookaheadViolationError` on backward violations. Verified invariant (`regime_invariant=True`, `factors_invariant=True`) under random `0.2x–4.0x` post-cutoff (`2022-06-15`) future price scrambling.
2. **Typed Blackboard Contracts ([`src/alpha_seeker/contracts.py`](src/alpha_seeker/contracts.py)):**
   Replaces brittle text handoffs with **Pydantic v2** schemas (`ResearchMandate`, `MarketRegimeTelemetry`, `FactorSnapshot`, `ExecutionCostEstimate`, `StrategyHypothesis`, `BacktestReport`, `RiskDecision`, `OOSVaultReport`) hashed with `SHA-256` at every agent boundary.
3. **Purged Split Isolation & Bailey–López de Prado Deflated Sharpe Ratio ([`src/alpha_seeker/stats.py`](src/alpha_seeker/stats.py)):**
   Strategies train on In-Sample (`2018–2021`), cross a **10-day purge gap**, and face an **Adversarial Risk Governor** on Purged Validation (`2022–2023`, spanning the 2022 rate-hike bear market) across 5 mandatory gates:
   - `VAL_MAX_DRAWDOWN` (`<= mandate max_val_drawdown_pct`)
   - `IS_TO_VAL_SHARPE_RETENTION` (anti-overfit decay guard)
   - `DEFLATED_SHARPE_RATIO` (DSR penalizing cumulative loop trial count $N$)
   - `PARAMETER_PLATEAU_STABILITY` (`+/-` grid perturbation stability vs lucky needle-in-haystack spikes)
   - `COST_STRESS_30BPS_SURVIVAL` (`30 bps` one-way fee + $2\times$ square-root volatility impact)
4. **Stock-Bond Correlation Breakdown Adaptation & Honest Abstention:**
   When `MacroRegimeTelemetry` detects stock-bond correlation flipping positive (`equity_bond_corr_63d = 0.3493 > 0.15`), `RiskGovernorAgent` issues `SWITCH_DEFENSE_DURATION_TO_TBILLS` (`TLT -> CASH_IRX` / `GLD`). When a mandate fails strict statistical gates across all refinement trials (e.g., `spy_trend_defense`), the system **abstains safely into `FALLBACK_SAFE_DEFENSIVE`** rather than overfitting a fragile policy.
5. **Single-Shot Locked Out-of-Sample Vault (`2024–2026`) & A2A Microservice ([`src/alpha_seeker/adk_a2a.py`](src/alpha_seeker/adk_a2a.py)):**
   Unseen `2024-01-16 .. 2026-10-30` evaluation runs strictly once after `LoopAgent` terminates, paired with a runnable Starlette A2A HTTP endpoint (`/.well-known/agent-card.json`, `/a2a/backtest`) and full Google ADK `SequentialAgent -> ParallelAgent -> LoopAgent` graph assembly (`build_adk_agents`).

---

## Verified Empirical Results (`2024-01-16` to `2026-10-30` Locked OOS Vault)

Full verifiable tables and per-trial diagnostics live in [`results/RESULTS.md`](results/RESULTS.md) and [`results/alpha_seeker_benchmark.json`](results/alpha_seeker_benchmark.json).

| Mandate | Governor Outcome | Trials | Approved / Fallback Policy | Guarded OOS Sharpe | Guarded Return | Guarded Max DD | Naive Loop Sharpe (DD) | B&H Sharpe (DD) | DD Cut vs B&H |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `spy_trend_defense` (`SPY`) | `FALLBACK_SAFE_DEFENSIVE` | 5 | `vol_breakout_collar` + `CASH_IRX` | **0.250** | +16.86% | **3.49%** | 0.735 (10.02%) | 0.945 (18.75%) | **-81.4%** |
| `qqq_convexity_guard` (`QQQ`) | `APPROVED` | 1 | `trend_defensive_allocation` + `TLT_GLD_50_50` | **0.354** | +23.53% | **10.11%** | 0.743 (11.45%) | 0.820 (22.77%) | **-55.6%** |
| `multi_asset_rotation` (6 ETFs) | `FALLBACK_SAFE_DEFENSIVE` | 5 | `vol_breakout_collar` + `GLD` | **0.895** | +38.65% | **8.17%** | 0.398 (16.09%) | 1.021 (20.27%) | **-59.7%** |
| `megacap_alpha_basket` (`AAPL, MSFT, NVDA, SPY`) | `APPROVED` | 3 | `vol_breakout_collar` + `GLD` | **0.733** | +36.42% | **9.47%** | 0.802 (14.15%) | 1.124 (24.71%) | **-61.7%** |

*All portfolio metrics are computed net of `10 bps` base one-way fee + square-root volatility impact over `^IRX` T-bill cash carry.*

---

## Architecture & Repository Layout

```text
google-ai-agents-intensive/
├── src/alpha_seeker/
│   ├── contracts.py        # Pydantic v2 blackboard, hypotheses, gates, OOS & trace schemas
│   ├── data_layer.py       # Strict F_t market store + SHA-256 manifest + future-scramble invariance test
│   ├── stats.py            # Causal weekly-alpha / daily-brake simulator, DSR(N), plateau check & purged val
│   ├── tools.py            # Pure quantitative FunctionTools shared across CI and Google ADK
│   ├── agents.py           # ParallelQuantTeam, StrategistAgent (Gemini optional), StrategyDev, OOSVaultEvaluator
│   ├── orchestrator.py     # End-to-end Sequential -> Parallel -> Loop -> OOS Vault coordinator
│   └── adk_a2a.py          # Real google.adk agent assembly + Starlette A2A HTTP microservice
├── data/
│   ├── alpha_universe_2018_2026.parquet  # 11 symbols x 2,220 sessions (24,420 asset-days)
│   ├── rf_irx_2018_2026.parquet          # 13-week US T-bill yield (^IRX)
│   └── manifest.json                     # Cryptographic SHA-256 checksums
├── scripts/
│   ├── build_market_cache.py             # Reproducible yfinance dataset builder
│   └── run_alpha_seeker_benchmark.py     # Generates results/RESULTS.md & results/alpha_seeker_benchmark.json
├── results/
│   ├── RESULTS.md
│   └── alpha_seeker_benchmark.json
├── tests/
│   ├── test_alpha_seeker_core.py         # PIT causality, DSR, OOS split leak & A2A HTTP/ADK verification
│   └── test_vm_execution.py              # Notebook integrity & live pipeline integration tests
├── 01-iterative-content-creator/         # Original Google AI Agents Intensive ADK capstone notebook
├── 02-advanced-research-assistant/       # Multi-turn research & A2A math notebook
└── 03-alpha-seeker-trading-agent/        # Original Alpha Seeker A2A ADK capstone notebook
```

---

## Quickstart & Verification

```bash
git clone https://github.com/Amanatar/google-ai-agents-intensive.git
cd google-ai-agents-intensive

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Reproduce full empirical benchmark & causality proof (~9s offline)
PYTHONPATH=src:. python scripts/run_alpha_seeker_benchmark.py

# 2. Run full verification test suite (PIT invariance, DSR, A2A HTTP endpoints, ADK graph & notebooks)
PYTHONPATH=src:. python -m pytest -v

# 3. Optional: enable live Gemini Strategist prior routing
export GOOGLE_API_KEY="your-key"
PYTHONPATH=src:. python scripts/run_alpha_seeker_benchmark.py --live-gemini

# 4. Serve standalone A2A Backtester microservice
PYTHONPATH=src:. uvicorn alpha_seeker.adk_a2a:a2a_http_app --host 127.0.0.1 --port 8001
```

## License
MIT License. Copyright 2026 Aman Atar.

# Alpha Seeker v2.0 — Empirical Walk-Forward & Falsification Results

- **Generated UTC:** `2026-12-16T08:51:23.160279+00:00`
- **Dataset:** `24,420` asset-days across `11` assets (`2018-01-02` to `2026-10-30`) + live 13-week US Treasury yield (`^IRX`)
- **Chronological Splits (Zero Peeking):** In-Sample `<= 2021-12-31` -> 10-day Purge -> Purged Validation `2022–2023` -> 10-day Purge -> **Locked OOS Vault `2024-01-16` to `2026-10-30`** (`702` trading days)
- **Point-in-Time ($\mathcal{F}_t$) Causality Check (`cutoff=2022-06-15`):** `regime_invariant=True`, `factors_invariant=True`
- **Total Wall-Clock Runtime:** `8.63s` (offline cached Parquet)

## 1. Locked Out-of-Sample Vault Summary (`2024–2026`, Single-Shot Evaluation)

| Mandate | Outcome | Trials | Approved / Selected Family | Defense | Guarded OOS Sharpe | Guarded Return | Guarded Max DD | Naive Loop Sharpe (DD) | B&H Sharpe (DD) | DD Cut vs B&H |
|---|---|---:|---|---|---:|---:|---:|---|---|---:|
| `spy_trend_defense` | `FALLBACK_SAFE_DEFENSIVE` | 5 | `vol_breakout_collar` | `CASH_IRX` | **0.250** | +16.86% | **3.49%** | 0.735 (10.02%) | 0.945 (18.75%) | **-81.4%** |
| `qqq_convexity_guard` | `APPROVED` | 1 | `trend_defensive_allocation` | `TLT_GLD_50_50` | **0.354** | +23.53% | **10.11%** | 0.743 (11.45%) | 0.820 (22.77%) | **-55.6%** |
| `multi_asset_rotation` | `FALLBACK_SAFE_DEFENSIVE` | 5 | `vol_breakout_collar` | `GLD` | **0.895** | +38.65% | **8.17%** | 0.398 (16.09%) | 1.021 (20.27%) | **-59.7%** |
| `megacap_alpha_basket` | `APPROVED` | 3 | `vol_breakout_collar` | `GLD` | **0.733** | +36.42% | **9.47%** | 0.802 (14.15%) | 1.124 (24.71%) | **-61.7%** |

## 2. Iterative Research & Adversarial Falsification Trace

### `spy_trend_defense` (63d Equity-Bond Corr at Val End: `0.3493`)

| Trial | Family | Defense | IS Sharpe | Purged Val Sharpe | Val Max DD | DSR(N) | Plateau Ret | 30 bps Stress Sharpe | Governor Decision | Failing Gates |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `trend_defensive_allocation` | `TLT` | 0.651 | -0.346 | 7.83% | 0.314 | 0.00 | -0.526 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 2 | `trend_defensive_allocation` | `CASH_IRX` | 0.589 | -0.098 | 8.06% | 0.375 | 0.00 | -0.175 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 3 | `dual_momentum_rotation` | `CASH_IRX` | 0.499 | 0.112 | 7.88% | 0.444 | -0.82 | -0.051 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 4 | `vol_breakout_collar` | `CASH_IRX` | 0.485 | 0.164 | 7.44% | 0.445 | 1.02 | -0.026 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 5 | `dual_momentum_rotation` | `CASH_IRX` | 0.317 | -0.496 | 8.34% | 0.132 | 0.00 | -0.764 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |

### `qqq_convexity_guard` (63d Equity-Bond Corr at Val End: `0.3493`)

| Trial | Family | Defense | IS Sharpe | Purged Val Sharpe | Val Max DD | DSR(N) | Plateau Ret | 30 bps Stress Sharpe | Governor Decision | Failing Gates |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `trend_defensive_allocation` | `TLT_GLD_50_50` | 0.628 | 0.736 | 6.15% | 0.849 | 0.95 | 0.699 | **APPROVED** | None |

### `multi_asset_rotation` (63d Equity-Bond Corr at Val End: `0.3493`)

| Trial | Family | Defense | IS Sharpe | Purged Val Sharpe | Val Max DD | DSR(N) | Plateau Ret | 30 bps Stress Sharpe | Governor Decision | Failing Gates |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `dual_momentum_rotation` | `TLT_GLD_50_50` | 0.722 | 0.166 | 11.55% | 0.592 | 1.55 | -0.124 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, COST_STRESS_30BPS_SURVIVAL |
| 2 | `dual_momentum_rotation` | `GLD` | 0.895 | 0.335 | 10.75% | 0.612 | 1.02 | 0.050 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, COST_STRESS_30BPS_SURVIVAL |
| 3 | `dual_momentum_rotation` | `GLD` | 0.793 | -0.102 | 11.81% | 0.330 | 0.00 | -0.306 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 4 | `vol_breakout_collar` | `GLD` | 0.703 | 0.297 | 8.26% | 0.519 | 1.18 | -0.008 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, COST_STRESS_30BPS_SURVIVAL |
| 5 | `vol_breakout_collar` | `GLD` | 0.552 | 0.324 | 8.83% | 0.515 | 0.99 | 0.099 | **REJECTED** | DEFLATED_SHARPE_RATIO, COST_STRESS_30BPS_SURVIVAL |

### `megacap_alpha_basket` (63d Equity-Bond Corr at Val End: `-0.0138`)

| Trial | Family | Defense | IS Sharpe | Purged Val Sharpe | Val Max DD | DSR(N) | Plateau Ret | 30 bps Stress Sharpe | Governor Decision | Failing Gates |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `dual_momentum_rotation` | `GLD` | 1.500 | 0.538 | 9.41% | 0.780 | 0.68 | 0.333 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, COST_STRESS_30BPS_SURVIVAL |
| 2 | `dual_momentum_rotation` | `GLD` | 1.577 | 0.007 | 12.16% | 0.432 | 1.74 | -0.114 | **REJECTED** | IS_TO_VAL_SHARPE_RETENTION, DEFLATED_SHARPE_RATIO, PARAMETER_PLATEAU_STABILITY, COST_STRESS_30BPS_SURVIVAL |
| 3 | `vol_breakout_collar` | `GLD` | 1.308 | 0.678 | 8.22% | 0.746 | 0.98 | 0.543 | **APPROVED** | None |

## 3. Transaction-Cost Stress Sweep (`0` to `30 bps` One-Way + Square-Root Impact, Locked OOS)

| Mandate | `0 bps` Sharpe | `5 bps` Sharpe | `10 bps` Sharpe | `15 bps` Sharpe | `30 bps` Sharpe | Annual Turnover |
|---|---:|---:|---:|---:|---:|---:|
| `spy_trend_defense` | 0.339 | 0.294 | 0.250 | 0.205 | 0.071 | 5.36x |
| `qqq_convexity_guard` | 0.433 | 0.396 | 0.354 | 0.320 | 0.178 | 9.48x |
| `multi_asset_rotation` | 0.982 | 0.932 | 0.895 | 0.867 | 0.719 | 6.03x |
| `megacap_alpha_basket` | 0.844 | 0.794 | 0.733 | 0.672 | 0.475 | 12.83x |

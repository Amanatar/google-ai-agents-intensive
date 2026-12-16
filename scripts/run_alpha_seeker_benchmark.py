"""Reproducible benchmark & empirical audit runner for Alpha Seeker v2.0."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from alpha_seeker import AlphaSeekerOrchestrator, PointInTimeMarketStore, ResearchMandate
from alpha_seeker.tools import tool_analyze_macro_regime, tool_compute_factor_snapshots


def build_default_mandates() -> list[ResearchMandate]:
    return [
        ResearchMandate(
            mandate_id="spy_trend_defense",
            mandate_text="Core S&P 500 adaptive trend-defense mandate targeting <= 10% validation drawdown.",
            universe=["SPY"],
            defense_symbol="TLT",
            max_val_drawdown_pct=10.0,
            target_vol=0.09,
        ),
        ResearchMandate(
            mandate_id="qqq_convexity_guard",
            mandate_text="Nasdaq-100 sleeve with dynamic drawdown braking and bond/gold defense.",
            universe=["QQQ"],
            defense_symbol="TLT_GLD_50_50",
            max_val_drawdown_pct=12.0,
            target_vol=0.10,
        ),
        ResearchMandate(
            mandate_id="multi_asset_rotation",
            mandate_text="Cross-asset ETF momentum rotation across SPY, QQQ, IWM, XLK, XLF, XLE with TLT_GLD defense.",
            universe=["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE"],
            defense_symbol="TLT_GLD_50_50",
            max_val_drawdown_pct=12.0,
            target_vol=0.10,
        ),
        ResearchMandate(
            mandate_id="megacap_alpha_basket",
            mandate_text="Liquid large-cap equity momentum sleeve (AAPL, MSFT, NVDA, SPY) guarded by DSR and GLD defense.",
            universe=["AAPL", "MSFT", "NVDA", "SPY"],
            defense_symbol="GLD",
            max_val_drawdown_pct=14.0,
            target_vol=0.11,
        ),
    ]


def render_results_markdown(payload: dict) -> str:
    lines = [
        "# Alpha Seeker v2.0 — Empirical Walk-Forward & Falsification Results",
        "",
        f"- **Generated UTC:** `{payload['generated_utc']}`",
        f"- **Dataset:** `{payload['dataset_summary']['total_asset_days']:,}` asset-days across `{len(payload['dataset_summary']['symbols'])}` assets (`{payload['dataset_summary']['date_min']}` to `{payload['dataset_summary']['date_max']}`) + live 13-week US Treasury yield (`^IRX`)",
        f"- **Chronological Splits (Zero Peeking):** In-Sample `<= 2021-12-31` -> 10-day Purge -> Purged Validation `2022–2023` -> 10-day Purge -> **Locked OOS Vault `{payload['mandates'][0]['oos_vault_report']['oos_start']}` to `{payload['mandates'][0]['oos_vault_report']['oos_end']}`** (`{payload['mandates'][0]['oos_vault_report']['trading_days']}` trading days)",
        rf"- **Point-in-Time ($\mathcal{{F}}_t$) Causality Check (`cutoff=2022-06-15`):** `regime_invariant={payload['causal_invariance']['regime_tool_invariant']}`, `factors_invariant={payload['causal_invariance']['factor_tool_invariant']}`",
        f"- **Total Wall-Clock Runtime:** `{payload['wall_seconds']:.2f}s` (offline cached Parquet)",
        "",
        "## 1. Locked Out-of-Sample Vault Summary (`2024–2026`, Single-Shot Evaluation)",
        "",
        "| Mandate | Outcome | Trials | Approved / Selected Family | Defense | Guarded OOS Sharpe | Guarded Return | Guarded Max DD | Naive Loop Sharpe (DD) | B&H Sharpe (DD) | DD Cut vs B&H |",
        "|---|---|---:|---|---|---:|---:|---:|---|---|---:|",
    ]
    for m in payload["mandates"]:
        oos = m["oos_vault_report"]
        g = oos["guarded_policy_metrics"]
        n = oos["naive_overfit_metrics"]
        b = oos["buy_and_hold_metrics"]
        h = m["approved_hypothesis"]
        lines.append(
            f"| `{m['mandate']['mandate_id']}` | `{m['final_status']}` | {len(m['trial_history'])} | "
            f"`{h['family']}` | `{h['defense_symbol']}` | "
            f"**{g['excess_sharpe']:.3f}** | {g['total_return_pct']:+.2f}% | **{g['max_drawdown_pct']:.2f}%** | "
            f"{n['excess_sharpe']:.3f} ({n['max_drawdown_pct']:.2f}%) | "
            f"{b['excess_sharpe']:.3f} ({b['max_drawdown_pct']:.2f}%) | **-{oos['max_dd_reduction_vs_bh_pct']:.1f}%** |"
        )

    lines.extend(["", "## 2. Iterative Research & Adversarial Falsification Trace", ""])
    for m in payload["mandates"]:
        lines.append(f"### `{m['mandate']['mandate_id']}` (63d Equity-Bond Corr at Val End: `{m['regime_telemetry']['equity_bond_corr_63d']}`)")
        lines.append("")
        lines.append("| Trial | Family | Defense | IS Sharpe | Purged Val Sharpe | Val Max DD | DSR(N) | Plateau Ret | 30 bps Stress Sharpe | Governor Decision | Failing Gates |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for rep, dec in zip(m["trial_history"], m["risk_decisions"]):
            hp = rep["hypothesis"]
            fg = ", ".join(dec["failing_gates"]) if dec["failing_gates"] else "None"
            lines.append(
                f"| {hp['trial_idx']} | `{hp['family']}` | `{hp['defense_symbol']}` | "
                f"{rep['in_sample']['excess_sharpe']:.3f} | {rep['validation']['excess_sharpe']:.3f} | "
                f"{rep['validation']['max_drawdown_pct']:.2f}% | {rep['deflated_sharpe_ratio']:.3f} | "
                f"{rep['plateau_retention']:.2f} | {rep['val_cost_stress_30bps']['excess_sharpe']:.3f} | "
                f"**{dec['status']}** | {fg} |"
            )
        lines.append("")

    lines.extend(["## 3. Transaction-Cost Stress Sweep (`0` to `30 bps` One-Way + Square-Root Impact, Locked OOS)", ""])
    lines.append("| Mandate | `0 bps` Sharpe | `5 bps` Sharpe | `10 bps` Sharpe | `15 bps` Sharpe | `30 bps` Sharpe | Annual Turnover |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in payload["mandates"]:
        cs = m["oos_vault_report"]["cost_sweep"]
        g = m["oos_vault_report"]["guarded_policy_metrics"]
        lines.append(
            f"| `{m['mandate']['mandate_id']}` | {cs['0_bps']['excess_sharpe']:.3f} | "
            f"{cs['5_bps']['excess_sharpe']:.3f} | {cs['10_bps']['excess_sharpe']:.3f} | "
            f"{cs['15_bps']['excess_sharpe']:.3f} | {cs['30_bps']['excess_sharpe']:.3f} | {g['annual_turnover']:.2f}x |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Alpha Seeker v2.0 full empirical verification.")
    parser.add_argument("--live-gemini", action="store_true", help="Enable live Gemini Strategist prior when GOOGLE_API_KEY is set.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    store = PointInTimeMarketStore(verify_checksum=True)
    orch = AlphaSeekerOrchestrator(store=store, use_llm_if_available=args.live_gemini)

    # Explicit F_t causal invariance check against scrambled post-cutoff rows
    cutoff = "2022-06-15"
    reg_inv = store.verify_causal_invariance(
        lambda s, dt: tool_analyze_macro_regime(s, "SPY", "TLT", as_of=dt),
        cutoff=cutoff,
    )
    fac_inv = store.verify_causal_invariance(
        lambda s, dt: tool_compute_factor_snapshots(s, ["SPY", "QQQ", "TLT"], as_of=dt),
        cutoff=cutoff,
    )
    assert reg_inv and fac_inv, "Point-in-time causality check failed!"

    results = [orch.run(m).model_dump() for m in build_default_mandates()]
    wall_sec = round(time.perf_counter() - t0, 3)

    manifest = json.loads((store.data_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_sec,
        "dataset_summary": manifest,
        "causal_invariance": {
            "cutoff_date": cutoff,
            "regime_tool_invariant": reg_inv,
            "factor_tool_invariant": fac_inv,
        },
        "mandates": results,
    }
    json_path = out_dir / "alpha_seeker_benchmark.json"
    md_path = out_dir / "RESULTS.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_results_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path} in {wall_sec:.2f}s (causal_invariance=PASS)")


if __name__ == "__main__":
    main()

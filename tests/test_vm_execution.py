"""Notebook integrity checks and real package pipeline smoke verification."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from alpha_seeker import PointInTimeMarketStore, ResearchMandate
from alpha_seeker.agents import ParallelQuantTeam, StrategistAgent
from alpha_seeker.tools import tool_evaluate_risk_committee, tool_run_purged_backtest


def test_notebooks_schema_and_clean_execution_outputs():
    nb_files = sorted(REPO_ROOT.glob("**/*.ipynb"))
    assert len(nb_files) >= 3, f"Expected at least 3 notebooks, found {len(nb_files)}"

    total_code_cells = 0
    total_errors_found = 0

    for nbf in nb_files:
        nb_data = json.loads(nbf.read_text(encoding="utf-8"))
        assert nb_data.get("nbformat", 0) >= 4, f"Invalid nbformat version in {nbf.name}"

        for idx, cell in enumerate(nb_data.get("cells", [])):
            if cell.get("cell_type") == "code":
                total_code_cells += 1
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        total_errors_found += 1

                # Verify non-magic Python cells parse cleanly (skipping multi-line ! / % shell continuations)
                src_lines = []
                in_shell_cont = False
                for ln in "".join(cell.get("source", [])).splitlines():
                    stripped = ln.strip()
                    if in_shell_cont:
                        in_shell_cont = stripped.endswith("\\")
                        continue
                    if stripped.startswith(("!", "%")):
                        in_shell_cont = stripped.endswith("\\")
                        continue
                    src_lines.append(ln)
                clean_src = "\n".join(src_lines).strip()
                # Skip async top-level await cells typical of Jupyter notebooks while checking syntax otherwise
                if clean_src and "await " not in clean_src:
                    compile(clean_src, f"{nbf.name}_cell_{idx}", "exec")

    assert total_errors_found == 0, f"Found {total_errors_found} error tracebacks in notebooks"


def test_real_parallel_recon_and_risk_governor_pipeline():
    store = PointInTimeMarketStore(verify_checksum=True)
    mandate = ResearchMandate(
        mandate_id="ci_smoke_megacap",
        mandate_text="Large-cap defensive trend/breakout check.",
        universe=["AAPL", "MSFT", "NVDA", "SPY"],
        defense_symbol="GLD",
        max_val_drawdown_pct=14.0,
        target_vol=0.11,
    )

    regime, factors, cost_est = ParallelQuantTeam().analyze(store, mandate)
    assert len(factors) == 4
    assert regime.regime_state in ("CALM", "TRANSITION", "STRESS")
    assert cost_est.estimated_one_way_fee_bps == 10.0

    strategist = StrategistAgent(use_llm_if_available=False)
    hyp = strategist.propose_initial_hypothesis(mandate, regime, factors, cost_est)
    report = tool_run_purged_backtest(store, hyp, mandate, n_trials_cumulative=1)
    decision = tool_evaluate_risk_committee(report, mandate, regime_telemetry=regime)

    assert decision.status in ("APPROVED", "REJECTED")
    assert len(report.gates) == 5

"""Fail-loud verifier ensuring Alpha Seeker benchmark JSON, RESULTS.md, and README.md match verbatim."""

import json
import pathlib


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    bench = json.loads((root / "results" / "alpha_seeker_benchmark.json").read_text(encoding="utf-8"))
    results_md = (root / "results" / "RESULTS.md").read_text(encoding="utf-8")
    readme_md = (root / "README.md").read_text(encoding="utf-8")

    ci_check = bench["causal_invariance"]
    assert ci_check["regime_tool_invariant"] is True
    assert ci_check["factor_tool_invariant"] is True
    assert bench["dataset_summary"]["total_asset_days"] == 24420

    for m in bench["mandates"]:
        mid = m["mandate"]["mandate_id"]
        oos = m["oos_vault_report"]
        g = oos["guarded_policy_metrics"]
        sr_str = f"{g['excess_sharpe']:.3f}"
        dd_str = f"{g['max_drawdown_pct']:.2f}%"
        cut_str = f"-{oos['max_dd_reduction_vs_bh_pct']:.1f}%"
        for text_blob, label in ((results_md, "RESULTS.md"), (readme_md, "README.md")):
            assert mid in text_blob, f"{label} missing mandate {mid}"
            assert sr_str in text_blob, f"{label} missing {mid} OOS Sharpe {sr_str}"
            assert dd_str in text_blob, f"{label} missing {mid} MaxDD {dd_str}"
            assert cut_str in text_blob, f"{label} missing {mid} DD cut {cut_str}"

    print(
        f"[VERIFIED] Alpha Seeker v2.0: {len(bench['mandates'])} mandates | "
        f"24,420 asset-days | causal_invariance=PASS"
    )


if __name__ == "__main__":
    main()

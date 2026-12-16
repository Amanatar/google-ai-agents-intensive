"""Build deterministically cached multi-asset OHLCV + ^IRX dataset for Alpha Seeker v2.0.

Uses yfinance (or existing local macro ETF cache when available) to fetch 11 liquid
US ETFs and mega-cap equities plus 13-week US T-bill yield (^IRX) across 2018-2026,
aligned on the common NYSE trading calendar with SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ALL_SYMBOLS = ["SPY", "QQQ", "TLT", "GLD", "IWM", "XLF", "XLE", "XLK", "AAPL", "MSFT", "NVDA"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    start_date = "2018-01-02"
    end_date = "2026-11-01"

    raw = yf.download(
        ALL_SYMBOLS,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=False,
        group_by="ticker",
    )

    frames = []
    for sym in ALL_SYMBOLS:
        sub = raw[sym].copy().reset_index()
        sub.columns = [str(c).lower().replace(" ", "_") for c in sub.columns]
        sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None)
        sub["symbol"] = sym
        frames.append(sub[["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]])

    panel = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["open", "high", "low", "close", "adj_close"])
        .sort_values(["symbol", "date"])
        .drop_duplicates(["symbol", "date"])
        .reset_index(drop=True)
    )

    common_dates = None
    for sym in ALL_SYMBOLS:
        sym_dates = set(panel.loc[panel["symbol"] == sym, "date"])
        common_dates = sym_dates if common_dates is None else (common_dates & sym_dates)

    panel = panel[panel["date"].isin(common_dates)].sort_values(["symbol", "date"]).reset_index(drop=True)

    irx_raw = yf.download("^IRX", start=start_date, end="2026-11-05", progress=False, auto_adjust=False)
    irx = irx_raw[["Close"]].reset_index()
    irx.columns = ["date", "irx_ann_pct"]
    irx["date"] = pd.to_datetime(irx["date"]).dt.tz_localize(None)
    irx = irx.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)

    panel_path = DATA_DIR / "alpha_universe_2018_2026.parquet"
    rf_path = DATA_DIR / "rf_irx_2018_2026.parquet"
    panel.to_parquet(panel_path, index=False, compression="zstd")
    irx.to_parquet(rf_path, index=False, compression="zstd")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": ALL_SYMBOLS,
        "trading_days": len(common_dates),
        "total_asset_days": int(len(panel)),
        "date_min": str(panel["date"].min().date()),
        "date_max": str(panel["date"].max().date()),
        "files": {
            "alpha_universe_2018_2026.parquet": {
                "sha256": sha256_file(panel_path),
                "bytes": panel_path.stat().st_size,
            },
            "rf_irx_2018_2026.parquet": {
                "sha256": sha256_file(rf_path),
                "bytes": rf_path.stat().st_size,
            },
        },
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

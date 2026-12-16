"""Strict Point-in-Time (F_t) market memory backed by checksummed Parquet snapshots."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


class LookaheadViolationError(RuntimeError):
    """Raised whenever a component attempts to inspect future prices past an as-of timestamp."""


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class PointInTimeMarketStore:
    """Immutable OHLCV + ^IRX market data store enforcing strict causal F_t slicing."""

    def __init__(
        self,
        data_dir: Optional[pathlib.Path] = None,
        verify_checksum: bool = True,
    ) -> None:
        repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
        self.data_dir = pathlib.Path(data_dir) if data_dir is not None else (repo_root / "data")
        self.panel_path = self.data_dir / "alpha_universe_2018_2026.parquet"
        self.rf_path = self.data_dir / "rf_irx_2018_2026.parquet"
        self.manifest_path = self.data_dir / "manifest.json"

        if not self.panel_path.exists() or not self.rf_path.exists():
            raise FileNotFoundError(
                f"Cached market parquet files not found under {self.data_dir}. Run scripts/build_market_cache.py."
            )

        if verify_checksum and self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            files_meta = manifest.get("files", {})
            for fname, path in [
                ("alpha_universe_2018_2026.parquet", self.panel_path),
                ("rf_irx_2018_2026.parquet", self.rf_path),
            ]:
                expected = files_meta.get(fname, {}).get("sha256")
                if expected:
                    actual = _sha256_file(path)
                    if actual != expected:
                        raise ValueError(f"Checksum mismatch for {fname}: expected {expected}, got {actual}")

        panel = pd.read_parquet(self.panel_path).copy()
        panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None)
        # Preserve split/dividend adjusted total-return series consistently across OHLC
        adj_factor = np.where(panel["close"] > 0, panel["adj_close"] / panel["close"], 1.0)
        panel["adj_open"] = panel["open"] * adj_factor
        panel["adj_high"] = panel["high"] * adj_factor
        panel["adj_low"] = panel["low"] * adj_factor
        panel["adj_close"] = panel["adj_close"]
        self._panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

        rf = pd.read_parquet(self.rf_path).copy()
        rf["date"] = pd.to_datetime(rf["date"]).dt.tz_localize(None)
        self._rf = rf.sort_values("date").drop_duplicates("date").set_index("date")["irx_ann_pct"]

        self.available_symbols: List[str] = sorted(self._panel["symbol"].unique().tolist())
        self.calendar: pd.DatetimeIndex = pd.DatetimeIndex(
            sorted(self._panel["date"].unique())
        )

    def slice_symbol_as_of(self, symbol: str, as_of: str | pd.Timestamp) -> pd.DataFrame:
        """Return OHLCV rows strictly <= as_of for a single symbol."""
        if symbol not in self.available_symbols:
            raise KeyError(f"Unknown symbol '{symbol}'. Available: {self.available_symbols}")
        ts = pd.Timestamp(as_of).tz_localize(None)
        if ts < self.calendar[0]:
            raise LookaheadViolationError(f"Requested as_of={ts.date()} precedes universe start {self.calendar[0].date()}")
        sub = self._panel[(self._panel["symbol"] == symbol) & (self._panel["date"] <= ts)].copy()
        if sub.empty:
            raise ValueError(f"Empty slice for {symbol} <= {ts.date()}")
        return sub.sort_values("date").reset_index(drop=True)

    def get_panels_as_of(
        self,
        symbols: Iterable[str],
        as_of: str | pd.Timestamp,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
        """Return wide aligned (close, high, low, volume, daily_rf) capped strictly at <= as_of."""
        sym_list = list(dict.fromkeys(symbols))
        missing = [s for s in sym_list if s not in self.available_symbols]
        if missing:
            raise KeyError(f"Unknown symbols requested: {missing}")

        ts = pd.Timestamp(as_of).tz_localize(None)
        sub = self._panel[self._panel["symbol"].isin(sym_list) & (self._panel["date"] <= ts)]
        if sub.empty:
            raise ValueError(f"No data available up to {ts.date()}")

        close_w = sub.pivot(index="date", columns="symbol", values="adj_close")[sym_list].sort_index()
        high_w = sub.pivot(index="date", columns="symbol", values="adj_high")[sym_list].sort_index()
        low_w = sub.pivot(index="date", columns="symbol", values="adj_low")[sym_list].sort_index()
        vol_w = sub.pivot(index="date", columns="symbol", values="volume")[sym_list].sort_index()

        # Causal forward-fill on RF up to each date in index (no bfill from future!)
        rf_aligned = (
            self._rf.loc[self._rf.index <= ts]
            .reindex(close_w.index, method="ffill")
            .fillna(0.0)
            / 100.0
            / 252.0
        )
        rf_aligned.name = "rf_daily"
        return close_w, high_w, low_w, vol_w, rf_aligned

    def get_rf_annual_pct_as_of(self, as_of: str | pd.Timestamp) -> float:
        ts = pd.Timestamp(as_of).tz_localize(None)
        hist = self._rf.loc[self._rf.index <= ts]
        if hist.empty:
            return 0.0
        return float(hist.iloc[-1])

    def clone_with_perturbed_future(
        self,
        cutoff: str | pd.Timestamp,
        seed: int = 99,
    ) -> "PointInTimeMarketStore":
        """Create a cloned store whose future rows (> cutoff) are scrambled to test F_t causality."""
        ts = pd.Timestamp(cutoff).tz_localize(None)
        rng = np.random.default_rng(seed)
        clone = object.__new__(PointInTimeMarketStore)
        clone.data_dir = self.data_dir
        clone.panel_path = self.panel_path
        clone.rf_path = self.rf_path
        clone.manifest_path = self.manifest_path
        clone.available_symbols = list(self.available_symbols)
        clone.calendar = self.calendar

        p_mod = self._panel.copy()
        future_mask = p_mod["date"] > ts
        noise = rng.uniform(0.2, 4.0, size=int(future_mask.sum()))
        for col in ["open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close", "volume"]:
            scaled = p_mod.loc[future_mask, col].astype(float) * noise
            if pd.api.types.is_integer_dtype(p_mod[col].dtype):
                p_mod[col] = p_mod[col].astype(float)
            p_mod.loc[future_mask, col] = scaled
        clone._panel = p_mod

        rf_mod = self._rf.copy()
        rf_future = rf_mod.index > ts
        rf_mod.loc[rf_future] = rng.uniform(0.0, 20.0, size=int(rf_future.sum()))
        clone._rf = rf_mod
        return clone

    def verify_causal_invariance(
        self,
        fn: Callable[["PointInTimeMarketStore", str], object],
        cutoff: str,
    ) -> bool:
        """Assert bit-exact identical output at cutoff when all data > cutoff is scrambled."""
        perturbed = self.clone_with_perturbed_future(cutoff=cutoff)
        out_orig = fn(self, cutoff)
        out_pert = fn(perturbed, cutoff)
        return out_orig == out_pert

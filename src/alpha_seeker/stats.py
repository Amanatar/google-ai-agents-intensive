"""Quantitative statistics, causal portfolio simulation, Deflated Sharpe Ratio, and purged validation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from alpha_seeker.contracts import (
    BacktestReport,
    DefenseInstrument,
    GateCheck,
    ResearchMandate,
    SplitMetrics,
    StrategyHypothesis,
)

EULER_GAMMA = 0.5772156649015329


def compute_rsi_series(close: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Wilder-style RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_garman_klass_vol(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Causal annualized range volatility proxy using high/low/close."""
    log_hl = np.log((high / low.replace(0.0, np.nan)).clip(lower=1e-6))
    prev_c = close.shift(1).replace(0.0, np.nan)
    log_cc = np.log((close / prev_c).clip(lower=1e-6)).fillna(0.0)
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_cc ** 2)).clip(lower=1e-10)
    return np.sqrt(gk_var.ewm(span=window, min_periods=5, adjust=False).mean() * 252.0).fillna(0.15)


def compute_split_metrics(
    net_ret: pd.Series,
    rf_daily: pd.Series,
    risky_exp: pd.Series,
    defense_exp: pd.Series,
    turnover: pd.Series,
    cost_paid: pd.Series,
    split_name: str,
) -> SplitMetrics:
    """Compute realistic risk-adjusted portfolio metrics over a contiguous date slice."""
    n = int(len(net_ret))
    if n < 5:
        raise ValueError(f"Split '{split_name}' has too few observations ({n}).")

    ret = net_ret.astype(float)
    rf = rf_daily.reindex(ret.index).fillna(0.0).astype(float)
    excess = ret - rf

    equity = (1.0 + ret).cumprod()
    total_ret = float(equity.iloc[-1] - 1.0)
    years = max(n / 252.0, 1e-4)
    cagr = float((max(equity.iloc[-1], 1e-6) ** (1.0 / years)) - 1.0)

    ann_vol = float(ret.std(ddof=1) * math.sqrt(252.0))
    ex_std = float(excess.std(ddof=1))
    sharpe = float((excess.mean() / ex_std) * math.sqrt(252.0)) if ex_std > 1e-12 else 0.0

    downside_ex = np.minimum(excess.to_numpy(), 0.0)
    down_dev = float(np.sqrt(np.mean(downside_ex ** 2)) * math.sqrt(252.0))
    sortino = float((excess.mean() * 252.0) / down_dev) if down_dev > 1e-12 else 0.0

    peaks = equity.cummax()
    dd = (equity / peaks) - 1.0
    max_dd = float(abs(dd.min()))
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0

    return SplitMetrics(
        split_name=split_name,
        start_date=str(ret.index[0].date()),
        end_date=str(ret.index[-1].date()),
        trading_days=n,
        total_return_pct=round(total_ret * 100.0, 3),
        cagr_pct=round(cagr * 100.0, 3),
        excess_sharpe=round(sharpe, 4),
        sortino=round(sortino, 4),
        calmar=round(calmar, 4),
        max_drawdown_pct=round(max_dd * 100.0, 3),
        ann_vol_pct=round(ann_vol * 100.0, 3),
        avg_risky_exposure_pct=round(float(risky_exp.mean() * 100.0), 2),
        avg_defense_exposure_pct=round(float(defense_exp.mean() * 100.0), 2),
        annual_turnover=round(float(turnover.mean() * 252.0), 3),
        total_cost_bps=round(float(cost_paid.sum() * 10000.0), 2),
    )


def compute_psr_and_dsr(
    net_ret: pd.Series,
    rf_daily: pd.Series,
    n_trials: int,
    trial_sharpe_std: float = 0.25,
) -> Tuple[float, float]:
    """Compute Probabilistic Sharpe Ratio (PSR) and Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR)."""
    excess = (net_ret - rf_daily.reindex(net_ret.index).fillna(0.0)).to_numpy(dtype=float)
    n = len(excess)
    if n < 20:
        return 0.0, 0.0

    std = float(np.std(excess, ddof=1))
    if std < 1e-12:
        return 0.0, 0.0

    sr_daily = float(np.mean(excess) / std)
    centered = excess - np.mean(excess)
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skew = m3 / (m2 ** 1.5 + 1e-18)
    # Non-excess Pearson kurtosis (>= 1.0) as defined in Bailey & Lopez de Prado (2014) Eq. (2)
    pearson_kurt = max(1.0, m4 / (m2 ** 2 + 1e-18))

    denom_sq = max(1e-8, 1.0 - skew * sr_daily + ((pearson_kurt - 1.0) / 4.0) * (sr_daily ** 2))
    sigma_sr_daily = math.sqrt(denom_sq / max(1, n - 1))

    psr_z = sr_daily / sigma_sr_daily
    psr = float(norm.cdf(psr_z))

    k = max(1, int(n_trials))
    if k == 1:
        sr_bench_ann = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k))
        z2 = float(norm.ppf(1.0 - 1.0 / (k * math.e)))
        sr_bench_ann = float(trial_sharpe_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))

    sr_bench_daily = sr_bench_ann / math.sqrt(252.0)
    dsr_z = (sr_daily - sr_bench_daily) / sigma_sr_daily
    dsr = float(norm.cdf(dsr_z))
    return round(psr, 4), round(dsr, 4)


def _trend_gated_defense_weights_and_returns(
    defense_symbol: DefenseInstrument,
    def_close_w: pd.DataFrame,
    rf_daily: pd.Series,
    sma_window: int = 126,
    mom_window: int = 63,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return causal trend-gated defensive returns and active participation multiplier.

    During tightening cycles (e.g. 2022-2023), long bonds fall alongside equities while
    short-duration ^IRX T-bills pay positive carry. A defensive ETF (TLT or GLD) is only
    entered when its trailing trend (close > SMA_126) and medium momentum (63d > 0) are
    both positive; otherwise defensive capital stays safely in ^IRX T-bills.
    """
    dates = def_close_w.index
    rf_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=float)

    if defense_symbol == "CASH_IRX":
        return np.zeros(len(dates), dtype=float), rf_arr

    def_rets = def_close_w.pct_change().fillna(0.0)
    def_sma = def_close_w.rolling(sma_window, min_periods=30).mean()
    def_mom = def_close_w.pct_change(mom_window).fillna(0.0)
    def_trend_ok = ((def_close_w > def_sma) & (def_mom > 0.0)).fillna(False).to_numpy(dtype=float)
    tlt_ret = def_rets["TLT"].to_numpy(dtype=float)
    gld_ret = def_rets["GLD"].to_numpy(dtype=float)
    cols = list(def_close_w.columns)
    tlt_idx = cols.index("TLT")
    gld_idx = cols.index("GLD")

    if defense_symbol == "TLT":
        active_mult = def_trend_ok[:, tlt_idx]
        ret_arr = active_mult * tlt_ret + (1.0 - active_mult) * rf_arr
        return active_mult, ret_arr
    if defense_symbol == "GLD":
        active_mult = def_trend_ok[:, gld_idx]
        ret_arr = active_mult * gld_ret + (1.0 - active_mult) * rf_arr
        return active_mult, ret_arr

    tlt_ok = def_trend_ok[:, tlt_idx]
    gld_ok = def_trend_ok[:, gld_idx]
    active_mult = 0.5 * tlt_ok + 0.5 * gld_ok
    ret_arr = 0.5 * (tlt_ok * tlt_ret + (1.0 - tlt_ok) * rf_arr) + 0.5 * (
        gld_ok * gld_ret + (1.0 - gld_ok) * rf_arr
    )
    return active_mult, ret_arr


def simulate_hypothesis_causal(
    hypothesis: StrategyHypothesis,
    close_w: pd.DataFrame,
    rf_daily: pd.Series,
    def_close_w: pd.DataFrame,
    fee_bps: float,
    impact_coeff: float,
) -> Dict[str, pd.Series]:
    """Run strictly causal t -> t+1 multi-asset or single-asset simulation with rebalance hysteresis & DD brake."""
    dates = close_w.index
    symbols = list(hypothesis.universe)
    sub_close = close_w[symbols]
    asset_rets = sub_close.pct_change().fillna(0.0)
    def_active_mult, def_ret_arr = _trend_gated_defense_weights_and_returns(
        hypothesis.defense_symbol,
        def_close_w,
        rf_daily,
    )

    fast_sma = sub_close.rolling(hypothesis.fast_window, min_periods=5).mean()
    slow_sma = sub_close.rolling(hypothesis.slow_window, min_periods=15).mean()
    # Smooth close with a 5-day causal EMA for signal triggers to eliminate 1-day SMA whipsaw churn
    signal_px = sub_close.ewm(span=5, min_periods=1, adjust=False).mean()
    ewma_vol = (
        asset_rets.ewm(span=hypothesis.vol_lookback, min_periods=10, adjust=False).std()
        * math.sqrt(252.0)
    ).clip(lower=0.04).fillna(0.18)
    mom_slow = sub_close.pct_change(hypothesis.slow_window).fillna(0.0)
    mom_fast = sub_close.pct_change(hypothesis.fast_window).fillna(0.0)

    n_days = len(dates)
    n_syms = len(symbols)
    close_arr = signal_px.to_numpy(dtype=float)
    raw_close_arr = sub_close.to_numpy(dtype=float)
    fast_arr = fast_sma.to_numpy(dtype=float)
    slow_arr = slow_sma.to_numpy(dtype=float)
    vol_arr = ewma_vol.to_numpy(dtype=float)
    mfast_arr = mom_fast.to_numpy(dtype=float)
    mslow_arr = mom_slow.to_numpy(dtype=float)

    warmup = max(30, min(hypothesis.slow_window // 2, 45))
    trend_up_mat = (close_arr > slow_arr) & (fast_arr >= slow_arr * 0.995)

    if hypothesis.family == "trend_defensive_allocation":
        raw_scores_mat = np.where(
            trend_up_mat,
            1.0,
            np.where((close_arr > fast_arr) & (mfast_arr > 0.0), 0.35, 0.0),
        )
    elif hypothesis.family == "dual_momentum_rotation":
        cand = np.where(trend_up_mat & (mslow_arr > 0.0), np.maximum(0.0, 0.6 * mslow_arr + 0.4 * mfast_arr), 0.0)
        if n_syms > 1:
            k = min(hypothesis.top_k_assets, n_syms)
            order = np.argsort(cand, axis=1)[:, -k:]
            rows_idx = np.arange(n_days)[:, None]
            selected = np.zeros_like(cand, dtype=bool)
            selected[rows_idx, order] = True
            raw_scores_mat = np.where(selected & (cand > 0.0), 1.0, 0.0)
        else:
            raw_scores_mat = np.where(cand > 0.0, 1.0, 0.0)
    elif hypothesis.family == "rsi_regime_filter":
        rsi_arr = np.column_stack(
            [compute_rsi_series(sub_close[s], window=hypothesis.rsi_window).to_numpy(dtype=float) for s in symbols]
        )
        raw_scores_mat = np.where(
            trend_up_mat & (rsi_arr <= hypothesis.rsi_entry_max),
            1.0,
            np.where(trend_up_mat, 0.45, 0.0),
        )
    else:  # vol_breakout_collar
        high_fast_arr = sub_close.rolling(hypothesis.fast_window, min_periods=1).max().to_numpy(dtype=float)
        dual_pos = (mslow_arr > 0.0) & (mfast_arr > -0.02)
        raw_scores_mat = np.where(
            trend_up_mat & (raw_close_arr >= 0.98 * high_fast_arr),
            1.0,
            np.where(trend_up_mat & dual_pos, 0.50, 0.0),
        )

    inv_vol_mat = np.where(raw_scores_mat > 0.0, raw_scores_mat * (hypothesis.vol_target / vol_arr), 0.0)
    active_counts = np.maximum(1, np.sum(inv_vol_mat > 0.0, axis=1, keepdims=True))
    base_risky_mat = inv_vol_mat / active_counts
    row_sums = np.sum(base_risky_mat, axis=1, keepdims=True)
    cap_scale = np.where(row_sums > hypothesis.max_gross_weight, hypothesis.max_gross_weight / np.maximum(row_sums, 1e-12), 1.0)
    base_risky_mat = (base_risky_mat * cap_scale).tolist()
    base_risky_sums = [sum(r) for r in base_risky_mat]
    asset_ret_rows = asset_rets.to_numpy(dtype=float).tolist()
    def_ret_list = def_ret_arr.tolist()
    def_mult_list = def_active_mult.tolist()
    rf_list = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=float).tolist()
    mean_daily_vol_list = (np.mean(vol_arr, axis=1) / math.sqrt(252.0)).tolist()

    w_risky_sum = [0.0] * n_days
    w_def = [0.0] * n_days
    net_ret = [0.0] * n_days
    turnover = [0.0] * n_days
    cost_paid = [0.0] * n_days

    prev_w_risky = [0.0] * n_syms
    prev_w_def = 0.0
    held_alpha_risky = [0.0] * n_syms
    held_alpha_sum = 0.0
    equity = 1.0
    eq_hist = [1.0] * n_days
    dd_brake = hypothesis.drawdown_brake_pct
    dd_soft = dd_brake * 0.50
    reb_buf = hypothesis.rebalance_buffer
    def_cap = hypothesis.defense_allocation_cap
    sqrt_fn = math.sqrt

    for t in range(n_days):
        prev_r_sum = 0.0
        gross_risky = 0.0
        a_row = asset_ret_rows[t]
        for j in range(n_syms):
            wj = prev_w_risky[j]
            prev_r_sum += wj
            gross_risky += wj * a_row[j]

        cash_prev = 1.0 - prev_r_sum - prev_w_def
        if cash_prev < 0.0:
            cash_prev = 0.0
        gross_t = gross_risky + prev_w_def * def_ret_list[t] + cash_prev * rf_list[t]

        if t < warmup:
            target_risky = [0.0] * n_syms
            target_def = 0.0
        else:
            # Weekly alpha rotation cadence (decoupled from daily drawdown governance)
            if t == warmup or ((t - warmup) % 5 == 0):
                held_alpha_risky = base_risky_mat[t]
                held_alpha_sum = base_risky_sums[t]

            tentative_eq = equity * (1.0 + gross_t)
            # Trailing 252-day high-water mark prevents ancient peaks from trapping risk forever
            win_start = t - 252 if t > 252 else 0
            trailing_peak = tentative_eq
            for k_idx in range(win_start, t):
                if eq_hist[k_idx] > trailing_peak:
                    trailing_peak = eq_hist[k_idx]
            curr_dd_pct = (1.0 - tentative_eq / (trailing_peak if trailing_peak > 1e-8 else 1e-8)) * 100.0
            if curr_dd_pct < 0.0:
                curr_dd_pct = 0.0

            # Smooth piecewise risk throttle enforced daily
            if curr_dd_pct >= dd_brake:
                dd_scale = 0.0
            elif curr_dd_pct > dd_soft:
                dd_scale = max(0.20, 1.0 - 0.80 * ((curr_dd_pct - dd_soft) / max(dd_brake - dd_soft, 1e-6)))
            else:
                dd_scale = 1.0

            target_risky = [v * dd_scale for v in held_alpha_risky]
            scaled_sum = held_alpha_sum * dd_scale
            unused_cap = 1.0 - scaled_sum
            if unused_cap < 0.0:
                unused_cap = 0.0
            uc65 = unused_cap * 0.65
            target_def = (def_cap if def_cap < uc65 else uc65) * def_mult_list[t]

        new_risky = [0.0] * n_syms
        tot_risky = 0.0
        for j in range(n_syms):
            tj = target_risky[j]
            pj = prev_w_risky[j]
            if abs(tj - pj) >= reb_buf or (tj == 0.0 and pj > 0.0):
                wj_new = tj
            else:
                wj_new = pj
            new_risky[j] = wj_new
            tot_risky += wj_new

        if abs(target_def - prev_w_def) >= reb_buf or target_def == 0.0:
            new_def = target_def
        else:
            new_def = prev_w_def

        tot_w = tot_risky + new_def
        if tot_w > 1.0 + 1e-9:
            inv_tot = 1.0 / tot_w
            for j in range(n_syms):
                new_risky[j] *= inv_tot
            new_def *= inv_tot
            tot_risky *= inv_tot

        turn_t = abs(new_def - prev_w_def)
        for j in range(n_syms):
            turn_t += abs(new_risky[j] - prev_w_risky[j])

        avg_daily_vol = mean_daily_vol_list[t] if t >= warmup else 0.01
        effective_bps = fee_bps + (impact_coeff * avg_daily_vol * 100.0 * sqrt_fn(turn_t if turn_t > 0.0 else 0.0))
        cost_t = turn_t * (effective_bps / 10000.0)

        net_t = gross_t - cost_t
        equity = equity * (1.0 + net_t)
        if equity < 1e-6:
            equity = 1e-6
        eq_hist[t] = equity

        w_risky_sum[t] = tot_risky
        w_def[t] = new_def
        net_ret[t] = net_t
        turnover[t] = turn_t
        cost_paid[t] = cost_t
        prev_w_risky = new_risky
        prev_w_def = new_def

    return {
        "net_ret": pd.Series(net_ret, index=dates, name="net_ret"),
        "risky_exp": pd.Series(w_risky_sum, index=dates, name="risky_exp"),
        "defense_exp": pd.Series(w_def, index=dates, name="defense_exp"),
        "turnover": pd.Series(turnover, index=dates, name="turnover"),
        "cost_paid": pd.Series(cost_paid, index=dates, name="cost_paid"),
    }


def _neighbor_hypotheses(h: StrategyHypothesis) -> List[StrategyHypothesis]:
    """Generate deterministic local parameter perturbations to verify a plateau rather than a lucky spike."""
    neighbors: List[StrategyHypothesis] = []
    perturbations = [
        {"fast_window": max(5, h.fast_window - 5), "slow_window": max(30, h.slow_window - 15)},
        {"fast_window": min(85, h.fast_window + 5), "slow_window": min(252, h.slow_window + 15)},
        {"vol_target": max(0.04, round(h.vol_target * 0.85, 3))},
        {"vol_target": min(0.28, round(h.vol_target * 1.15, 3))},
    ]
    for i, patch in enumerate(perturbations):
        data = h.model_dump()
        data.update(patch)
        data["hypothesis_id"] = f"{h.hypothesis_id}_nbr{i}"
        neighbors.append(StrategyHypothesis(**data))
    return neighbors


def evaluate_hypothesis_purged(
    hypothesis: StrategyHypothesis,
    mandate: ResearchMandate,
    close_trainval: pd.DataFrame,
    rf_trainval: pd.Series,
    def_trainval: pd.DataFrame,
    n_trials_cumulative: int,
) -> BacktestReport:
    """Evaluate a candidate strictly on In-Sample + Purged Validation (<= val_end), zero OOS access."""
    splits = mandate.splits
    is_end_ts = pd.Timestamp(splits.in_sample_end)
    val_end_ts = pd.Timestamp(splits.val_end)

    dates = close_trainval.index
    if dates[-1] > val_end_ts:
        raise ValueError("Close panel passed to evaluate_hypothesis_purged must not exceed val_end!")

    sim = simulate_hypothesis_causal(
        hypothesis=hypothesis,
        close_w=close_trainval,
        rf_daily=rf_trainval,
        def_close_w=def_trainval,
        fee_bps=mandate.fee_bps,
        impact_coeff=mandate.impact_coeff,
    )
    sim_stress = simulate_hypothesis_causal(
        hypothesis=hypothesis,
        close_w=close_trainval,
        rf_daily=rf_trainval,
        def_close_w=def_trainval,
        fee_bps=30.0,
        impact_coeff=mandate.impact_coeff * 2.0,
    )

    is_mask = dates <= is_end_ts
    # Explicit chronological purge gap between IS end and Validation start
    is_end_pos = int(np.searchsorted(dates.to_numpy(), is_end_ts.to_datetime64(), side="right")) - 1
    val_start_pos = min(len(dates) - 1, is_end_pos + splits.purge_days)
    val_mask = np.zeros(len(dates), dtype=bool)
    val_mask[val_start_pos:] = True

    is_metrics = compute_split_metrics(
        sim["net_ret"].iloc[is_mask],
        rf_trainval,
        sim["risky_exp"].iloc[is_mask],
        sim["defense_exp"].iloc[is_mask],
        sim["turnover"].iloc[is_mask],
        sim["cost_paid"].iloc[is_mask],
        "in_sample",
    )
    val_metrics = compute_split_metrics(
        sim["net_ret"].iloc[val_mask],
        rf_trainval,
        sim["risky_exp"].iloc[val_mask],
        sim["defense_exp"].iloc[val_mask],
        sim["turnover"].iloc[val_mask],
        sim["cost_paid"].iloc[val_mask],
        "purged_validation",
    )
    stress_metrics = compute_split_metrics(
        sim_stress["net_ret"].iloc[val_mask],
        rf_trainval,
        sim_stress["risky_exp"].iloc[val_mask],
        sim_stress["defense_exp"].iloc[val_mask],
        sim_stress["turnover"].iloc[val_mask],
        sim_stress["cost_paid"].iloc[val_mask],
        "purged_val_30bps_stress",
    )

    psr, dsr = compute_psr_and_dsr(
        sim["net_ret"].iloc[val_mask],
        rf_trainval,
        n_trials=n_trials_cumulative,
    )
    val_to_is_ratio = round(
        val_metrics.excess_sharpe / max(is_metrics.excess_sharpe, 0.20),
        4,
    ) if is_metrics.excess_sharpe > 0 else 0.0

    # Parameter sensitivity plateau check on validation
    nbr_sharpes: List[float] = []
    for nbr in _neighbor_hypotheses(hypothesis):
        nbr_sim = simulate_hypothesis_causal(
            hypothesis=nbr,
            close_w=close_trainval,
            rf_daily=rf_trainval,
            def_close_w=def_trainval,
            fee_bps=mandate.fee_bps,
            impact_coeff=mandate.impact_coeff,
        )
        nbr_m = compute_split_metrics(
            nbr_sim["net_ret"].iloc[val_mask],
            rf_trainval,
            nbr_sim["risky_exp"].iloc[val_mask],
            nbr_sim["defense_exp"].iloc[val_mask],
            nbr_sim["turnover"].iloc[val_mask],
            nbr_sim["cost_paid"].iloc[val_mask],
            "nbr_val",
        )
        nbr_sharpes.append(nbr_m.excess_sharpe)

    plateau_min = round(min(nbr_sharpes), 4)
    plateau_mean = sum(nbr_sharpes) / len(nbr_sharpes)
    plateau_retention = round(
        plateau_mean / max(val_metrics.excess_sharpe, 0.15),
        4,
    ) if val_metrics.excess_sharpe > 0 else 0.0

    gates = [
        GateCheck(
            gate_name="VAL_MAX_DRAWDOWN",
            passed=val_metrics.max_drawdown_pct <= mandate.max_val_drawdown_pct,
            observed=val_metrics.max_drawdown_pct,
            threshold=f"<= {mandate.max_val_drawdown_pct:.2f}%",
            detail="Purged validation (2022-2023 bear/recovery) max drawdown budget.",
        ),
        GateCheck(
            gate_name="IS_TO_VAL_SHARPE_RETENTION",
            passed=val_to_is_ratio >= mandate.min_val_to_is_sharpe_ratio,
            observed=val_to_is_ratio,
            threshold=f">= {mandate.min_val_to_is_sharpe_ratio:.2f}",
            detail="Prevents in-sample curve-fitting collapse across regime shift.",
        ),
        GateCheck(
            gate_name="DEFLATED_SHARPE_RATIO",
            passed=dsr >= mandate.min_deflated_sharpe,
            observed=dsr,
            threshold=f">= {mandate.min_deflated_sharpe:.2f} (N={n_trials_cumulative} trials)",
            detail="Bailey-Lopez de Prado DSR correcting for loop search multiplicity.",
        ),
        GateCheck(
            gate_name="PARAMETER_PLATEAU_STABILITY",
            passed=(plateau_retention >= mandate.min_plateau_retention) and (plateau_min > 0.0),
            observed=plateau_retention,
            threshold=f">= {mandate.min_plateau_retention:.2f} & nbr_min > 0",
            detail="Ensures parameter robustness over neighbor grid rather than isolated spike.",
        ),
        GateCheck(
            gate_name="COST_STRESS_30BPS_SURVIVAL",
            passed=stress_metrics.excess_sharpe >= mandate.min_cost_stress_sharpe,
            observed=stress_metrics.excess_sharpe,
            threshold=f">= {mandate.min_cost_stress_sharpe:.2f} Excess Sharpe @ 30 bps",
            detail="Survivability under triple slippage stress + squared-root impact.",
        ),
    ]

    return BacktestReport(
        hypothesis=hypothesis,
        in_sample=is_metrics,
        validation=val_metrics,
        val_cost_stress_30bps=stress_metrics,
        is_to_val_sharpe_ratio=val_to_is_ratio,
        deflated_sharpe_ratio=dsr,
        probabilistic_sharpe_ratio=psr,
        plateau_min_sharpe=plateau_min,
        plateau_retention=plateau_retention,
        n_trials_cumulative=n_trials_cumulative,
        gates=gates,
        all_gates_passed=all(g.passed for g in gates),
    )


def evaluate_naive_overfit_loop(
    mandate: ResearchMandate,
    close_trainval: pd.DataFrame,
    rf_trainval: pd.Series,
    def_trainval: pd.DataFrame,
) -> StrategyHypothesis:
    """Baseline simulating the original unguarded notebook LoopAgent: optimizes IS Sharpe with fast window & no Val/DSR gate."""
    is_end_ts = pd.Timestamp(mandate.splits.in_sample_end)
    is_mask = close_trainval.index <= is_end_ts

    # Naive IS grid: fast reactive parameters with higher vol target & minimal smoothing (high IS Sharpe, brittle OOS!)
    candidates = [
        StrategyHypothesis(
            hypothesis_id="naive_is_reactive_fast",
            trial_idx=1,
            family="trend_defensive_allocation",
            universe=mandate.universe,
            defense_symbol=mandate.defense_symbol,
            fast_window=7,
            slow_window=30,
            vol_lookback=10,
            vol_target=0.20,
            max_gross_weight=1.0,
            drawdown_brake_pct=14.0,
            cooldown_days=2,
            rebalance_buffer=0.0,
            rationale="Unguarded fast in-sample search maximizing 2018-2021 Sharpe only.",
        ),
        StrategyHypothesis(
            hypothesis_id="naive_is_breakout_levered",
            trial_idx=2,
            family="vol_breakout_collar",
            universe=mandate.universe,
            defense_symbol=mandate.defense_symbol,
            fast_window=10,
            slow_window=40,
            vol_lookback=12,
            vol_target=0.22,
            max_gross_weight=1.0,
            drawdown_brake_pct=14.5,
            cooldown_days=2,
            rebalance_buffer=0.0,
            rationale="High-turnover IS breakout tuned without purged validation or DSR penalty.",
        ),
    ]
    best_h = candidates[0]
    best_sr = -999.0
    for h in candidates:
        sim = simulate_hypothesis_causal(
            hypothesis=h,
            close_w=close_trainval,
            rf_daily=rf_trainval,
            def_close_w=def_trainval,
            fee_bps=0.0,  # Classic naive loop ignores realistic friction!
            impact_coeff=0.0,
        )
        m_is = compute_split_metrics(
            sim["net_ret"].iloc[is_mask],
            rf_trainval,
            sim["risky_exp"].iloc[is_mask],
            sim["defense_exp"].iloc[is_mask],
            sim["turnover"].iloc[is_mask],
            sim["cost_paid"].iloc[is_mask],
            "naive_in_sample",
        )
        if m_is.max_drawdown_pct <= mandate.max_val_drawdown_pct + 2.0 and m_is.excess_sharpe > best_sr:
            best_sr = m_is.excess_sharpe
            best_h = h
    return best_h

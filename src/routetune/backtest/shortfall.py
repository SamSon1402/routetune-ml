"""Execution cost model + implementation-shortfall backtest.

The cost model encodes the classic trade-off: trading faster (higher
participation) raises **market impact** but lowers **timing risk**. Impact is
also scaled by a liquidity factor, so thinner names pay more to trade fast and
their optimal participation is lower. The interior optimum therefore depends on
both volatility/regime and liquidity — which is what makes per-instrument tuning
worthwhile.

    shortfall(bps) = impact + timing + spread_cost
        impact      = IMPACT_K * liq * sigma * participation
        timing      = TIMING_K * sigma * regime_w / (participation + eps)
        spread_cost = SPREAD_K * spread_bps * (1 - 0.5 * dark_frac)
        liq         = sqrt(REF_ADV / adv_eur)        # >1 for illiquid names

Closed-form optimum (sigma cancels):
        part* = sqrt( (TIMING_K * regime_w) / (IMPACT_K * liq) ) - eps
"""
from __future__ import annotations

import numpy as np

from routetune.models import InstrumentFeatures, ParamSet, Regime

IMPACT_K = 64.0
TIMING_K = 1.8
SPREAD_K = 0.6
REF_ADV = 200e6
_EPS = 0.05

# How strongly timing risk bites per regime (volatile => finish faster).
REGIME_WEIGHT = {Regime.CALM: 1.0, Regime.VOLATILE: 1.9, Regime.TRENDING: 1.4}


def _liquidity_factor(adv_eur: float) -> float:
    # Compressed (exponent 0.3, capped) so genuinely illiquid names cost more to
    # trade fast without producing theatrical numbers.
    return float(np.clip((REF_ADV / adv_eur) ** 0.3, 0.5, 2.5))


def expected_shortfall_bps(params: ParamSet, inst: InstrumentFeatures, regime: Regime) -> float:
    """Expected implementation shortfall for a parameter set on one instrument."""
    sigma = inst.realised_vol
    part = max(params.max_participation / 100.0, 1e-3)
    dark = params.dark_allocation / 100.0
    rw = REGIME_WEIGHT[regime]
    liq = _liquidity_factor(inst.adv_eur)

    impact = IMPACT_K * liq * sigma * part
    timing = TIMING_K * sigma * rw / (part + _EPS)
    spread_cost = SPREAD_K * inst.spread_bps * (1.0 - 0.5 * dark)
    return float(impact + timing + spread_cost)


def optimal_participation(inst: InstrumentFeatures, regime: Regime) -> float:
    """Closed-form participation that minimises the impact+timing trade-off."""
    rw = REGIME_WEIGHT[regime]
    liq = _liquidity_factor(inst.adv_eur)
    a = IMPACT_K * liq * inst.realised_vol
    b = TIMING_K * inst.realised_vol * rw
    part_star = np.sqrt(b / a) - _EPS
    return float(np.clip(part_star, 0.02, 0.40))


def backtest(params: ParamSet, baseline: ParamSet, inst: InstrumentFeatures,
             regime: Regime, n_sessions: int = 252, seed: int = 7) -> tuple[float, float]:
    """Monte-Carlo the shortfall of `params` vs `baseline` over many sessions.

    Returns (mean_shortfall_bps, improvement_bps). Each session perturbs sigma to
    represent day-to-day variation; the better set should win on average."""
    rng = np.random.default_rng(seed)
    tuned, base = [], []
    for _ in range(n_sessions):
        jitter = float(rng.normal(1.0, 0.08))
        noisy = inst.model_copy(update={"realised_vol": inst.realised_vol * jitter})
        tuned.append(expected_shortfall_bps(params, noisy, regime))
        base.append(expected_shortfall_bps(baseline, noisy, regime))

    mean_tuned = float(np.mean(tuned))
    improvement = float(np.mean(base) - mean_tuned)
    return round(mean_tuned, 2), round(improvement, 2)

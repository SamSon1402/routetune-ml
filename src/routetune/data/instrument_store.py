"""Synthetic instrument universe + training-label generation.

The universe mirrors a liquid EU equity book plus a couple of thin-history names
(ALTEN, VLA.PA) that exercise the cold-start path. Training labels are produced
by optimising the cost model per (instrument, regime), so the regressor in
`optimizer/param_model.py` learns to reproduce a real optimiser.

INTEGRATION: replace `training_table()` with a query against the TCA warehouse
that returns realised-optimal params per (instrument, regime, week).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from routetune.backtest.shortfall import optimal_participation
from routetune.models import InstrumentFeatures, ParamSet, Regime

UNIVERSE: list[InstrumentFeatures] = [
    InstrumentFeatures(ticker="TTE.PA",  name="TotalEnergies", adv_eur=312e6, realised_vol=0.18, spread_bps=1.1, sector="Energy",      history_days=2520),
    InstrumentFeatures(ticker="MC.PA",   name="LVMH",          adv_eur=420e6, realised_vol=0.22, spread_bps=0.9, sector="Luxury",      history_days=2520),
    InstrumentFeatures(ticker="OR.PA",   name="L'Oreal",       adv_eur=198e6, realised_vol=0.17, spread_bps=1.3, sector="Consumer",    history_days=2520),
    InstrumentFeatures(ticker="BNP.PA",  name="BNP Paribas",   adv_eur=255e6, realised_vol=0.29, spread_bps=1.4, sector="Banks",       history_days=2520),
    InstrumentFeatures(ticker="GLE.PA",  name="Societe Gen.",  adv_eur=140e6, realised_vol=0.34, spread_bps=1.9, sector="Banks",       history_days=2520),
    InstrumentFeatures(ticker="STMPA",   name="STMicro",       adv_eur=175e6, realised_vol=0.38, spread_bps=2.1, sector="Semis",       history_days=2520),
    InstrumentFeatures(ticker="ALTEN",   name="Alten",         adv_eur=11e6,  realised_vol=0.25, spread_bps=4.2, sector="IT services", history_days=430),
    InstrumentFeatures(ticker="VLA.PA",  name="Valneva",       adv_eur=6e6,   realised_vol=0.47, spread_bps=9.8, sector="Biotech",     history_days=270),
]


def get_instrument(ticker: str) -> InstrumentFeatures:
    for i in UNIVERSE:
        if i.ticker == ticker:
            return i
    raise KeyError(f"unknown instrument {ticker!r}")


def _optimal_params(inst: InstrumentFeatures, regime: Regime) -> ParamSet:
    """Derive a coherent 'ground-truth' parameter set from the cost model.

    Participation is the closed-form optimum; the other parameters are set to be
    consistent with it (faster trading -> higher aggressivity/urgency, larger
    slices; wider spread -> more dark)."""
    part = optimal_participation(inst, regime) * 100.0           # %
    aggressivity = float(np.clip(20 + part * 1.4, 10, 90))
    urgency = float(np.clip(15 + part * 1.6, 10, 90))
    slice_size = float(np.clip(part * 2.2, 20, 80))
    dark = float(np.clip(18 + inst.spread_bps * 3.0, 10, 55))
    peg = {Regime.CALM: 38, Regime.VOLATILE: 62, Regime.TRENDING: 30}[regime]
    return ParamSet(aggressivity=aggressivity, peg_offset=peg, max_participation=part,
                    slice_size=slice_size, dark_allocation=dark, urgency=urgency)


def training_table(noise: float = 0.04, seed: int = 11) -> pd.DataFrame:
    """One row per (liquid instrument, regime) with feature + label columns.

    Cold (thin-history) instruments are excluded from training — that's the whole
    point of the cold-start path. A little label noise keeps the regressor honest.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for inst in UNIVERSE:
        if inst.is_cold:
            continue
        for regime in Regime:
            params = _optimal_params(inst, regime)
            jitter = [p * (1 + rng.normal(0, noise)) for p in params.as_vector()]
            rows.append({
                "ticker": inst.ticker, "regime": regime.value,
                "adv_eur": inst.adv_eur, "realised_vol": inst.realised_vol,
                "spread_bps": inst.spread_bps, "sector": inst.sector,
                **{k: v for k, v in zip(
                    ["y_aggr", "y_peg", "y_part", "y_slice", "y_dark", "y_urg"], jitter)},
            })
    return pd.DataFrame(rows)

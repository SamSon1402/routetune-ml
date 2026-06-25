"""Feature engineering: instrument characteristics + regime -> model matrix.

Kept deliberately small and legible. ADV is log-scaled (it spans two orders of
magnitude), sector is one-hot, regime is one-hot. The same transformer is used at
train and inference time so there's no train/serve skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from routetune.models import InstrumentFeatures, Regime

SECTORS = ["Energy", "Luxury", "Consumer", "Banks", "Semis", "IT services", "Biotech"]
_NUMERIC = ["log_adv", "realised_vol", "spread_bps"]


def _base_row(adv_eur: float, vol: float, spread: float, sector: str, regime: str) -> dict:
    row = {
        "log_adv": float(np.log10(adv_eur)),
        "realised_vol": vol,
        "spread_bps": spread,
    }
    for s in SECTORS:
        row[f"sector_{s}"] = 1.0 if sector == s else 0.0
    for r in Regime:
        row[f"regime_{r.value}"] = 1.0 if regime == r.value else 0.0
    return row


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised feature build for the training table."""
    rows = [_base_row(r.adv_eur, r.realised_vol, r.spread_bps, r.sector, r.regime)
            for r in df.itertuples()]
    return pd.DataFrame(rows)


def featurize_one(inst: InstrumentFeatures, regime: Regime) -> pd.DataFrame:
    """Single-instrument feature row for inference."""
    return pd.DataFrame([_base_row(inst.adv_eur, inst.realised_vol,
                                   inst.spread_bps, inst.sector, regime.value)])


def cluster_features(inst: InstrumentFeatures) -> np.ndarray:
    """Regime-independent features used for instrument clustering."""
    return np.array([np.log10(inst.adv_eur), inst.realised_vol, inst.spread_bps])

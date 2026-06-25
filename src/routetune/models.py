"""Typed domain objects shared across the pipeline."""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel


class Regime(StrEnum):
    CALM = "calm"
    VOLATILE = "volatile"
    TRENDING = "trending"


class InstrumentFeatures(BaseModel):
    """Raw, human-readable instrument characteristics (pre-engineering)."""

    ticker: str
    name: str
    adv_eur: float          # average daily value traded, EUR
    realised_vol: float     # annualised, e.g. 0.22
    spread_bps: float
    sector: str
    history_days: int       # days of usable TCA history

    @property
    def is_cold(self) -> bool:
        from routetune.config import settings
        return self.history_days < settings.cold_history_days


class ParamSet(BaseModel):
    """A full SOR parameter recommendation. Values are 0-100 unless noted."""

    aggressivity: float
    peg_offset: float
    max_participation: float    # % of ADV
    slice_size: float
    dark_allocation: float      # %
    urgency: float

    def as_vector(self) -> list[float]:
        return [self.aggressivity, self.peg_offset, self.max_participation,
                self.slice_size, self.dark_allocation, self.urgency]

    @classmethod
    def from_vector(cls, v: list[float]) -> "ParamSet":
        keys = ["aggressivity", "peg_offset", "max_participation",
                "slice_size", "dark_allocation", "urgency"]
        return cls(**dict(zip(keys, [round(float(x), 1) for x in v])))


# Desk defaults — the baseline every recommendation is measured against.
DESK_DEFAULTS = ParamSet(
    aggressivity=35, peg_offset=50, max_participation=18,
    slice_size=45, dark_allocation=25, urgency=40,
)


class Recommendation(BaseModel):
    ticker: str
    regime: Regime
    cluster_id: int
    cold_start: bool            # did we shrink to the cluster prior?
    params: ParamSet
    expected_shortfall_bps: float
    improvement_bps: float      # vs desk defaults, same instrument/regime

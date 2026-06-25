"""The parameter recommender.

A multi-output gradient-boosted regressor learns `features + regime -> param
vector` by imitating the cost-model optimiser (amortised optimisation). For cold
instruments we shrink the model's output towards the cluster prior, with the
shrinkage weight growing as history shrinks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from routetune.clustering.instrument_cluster import InstrumentClusterer
from routetune.config import settings
from routetune.data.instrument_store import UNIVERSE, training_table
from routetune.features.pipeline import build_matrix, featurize_one
from routetune.backtest.shortfall import backtest
from routetune.models import DESK_DEFAULTS, InstrumentFeatures, ParamSet, Recommendation, Regime

_LABELS = ["y_aggr", "y_peg", "y_part", "y_slice", "y_dark", "y_urg"]


@dataclass
class RouteTuneModel:
    regressor: MultiOutputRegressor
    clusterer: InstrumentClusterer
    feature_cols: list[str]

    def recommend(self, inst: InstrumentFeatures, regime: Regime) -> tuple[ParamSet, int, bool]:
        """Return (params, cluster_id, cold_start_flag)."""
        x = featurize_one(inst, regime).reindex(columns=self.feature_cols, fill_value=0.0)
        pred = self.regressor.predict(x)[0]
        params = ParamSet.from_vector(pred.tolist())

        cluster_id = self.clusterer.predict(inst)
        if inst.is_cold:
            prior = self.clusterer.prior(cluster_id)
            params = _shrink(params, prior, inst.history_days)
            return params, cluster_id, True
        return params, cluster_id, False


def _shrink(pred: ParamSet, prior: ParamSet, history_days: int) -> ParamSet:
    """Convex-combine model output with the cluster prior.

    weight on the prior = 1 when there is no history, decaying to 0 as history
    approaches the 'cold' threshold.
    """
    w_prior = float(np.clip(1.0 - history_days / settings.cold_history_days, 0.0, 1.0))
    blended = [(1 - w_prior) * p + w_prior * q
               for p, q in zip(pred.as_vector(), prior.as_vector())]
    return ParamSet.from_vector(blended)


def train() -> RouteTuneModel:
    """Fit clustering + the multi-output regressor on the synthetic universe."""
    table = training_table()
    x = build_matrix(table)
    y = table[_LABELS].to_numpy()

    base = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05)
    regressor = MultiOutputRegressor(base).fit(x, y)

    clusterer = InstrumentClusterer(n_clusters=settings.n_clusters).fit(UNIVERSE)
    _attach_cluster_priors(clusterer, regressor, x.columns.tolist())
    return RouteTuneModel(regressor, clusterer, x.columns.tolist())


def _attach_cluster_priors(clusterer: InstrumentClusterer,
                           regressor: MultiOutputRegressor,
                           feature_cols: list[str]) -> None:
    """Cluster prior = mean predicted params over the liquid members of a cluster
    (averaged across regimes)."""
    members: dict[int, list[list[float]]] = {c: [] for c in range(clusterer.n_clusters)}
    for inst in UNIVERSE:
        if inst.is_cold:
            continue
        cid = clusterer.predict(inst)
        for regime in Regime:
            x = featurize_one(inst, regime).reindex(columns=feature_cols, fill_value=0.0)
            members[cid].append(regressor.predict(x)[0].tolist())
    # Global fallback so a cluster made up solely of cold names still has a prior.
    all_vecs = [v for vs in members.values() for v in vs]
    global_prior = ParamSet.from_vector(np.mean(all_vecs, axis=0).tolist())
    for cid in range(clusterer.n_clusters):
        vecs = members[cid]
        prior = ParamSet.from_vector(np.mean(vecs, axis=0).tolist()) if vecs else global_prior
        clusterer.set_prior(cid, prior)


def recommend_with_guardrail(model: "RouteTuneModel", inst: InstrumentFeatures,
                             regime: Regime) -> Recommendation:
    """Serve a recommendation, but never propose a change that fails to beat the
    incumbent desk defaults on backtest. If the model's params don't improve, we
    hold defaults — a best-execution guardrail the desk can trust."""
    params, cluster_id, cold = model.recommend(inst, regime)
    shortfall, improvement = backtest(params, DESK_DEFAULTS, inst, regime)
    if improvement <= 0:
        params = DESK_DEFAULTS
        shortfall, improvement = backtest(DESK_DEFAULTS, DESK_DEFAULTS, inst, regime)
    return Recommendation(
        ticker=inst.ticker, regime=regime, cluster_id=cluster_id, cold_start=cold,
        params=params, expected_shortfall_bps=shortfall, improvement_bps=improvement,
    )

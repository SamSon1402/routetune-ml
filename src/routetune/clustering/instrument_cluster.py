"""Instrument clustering for cold-start.

Liquid names are clustered in standardised feature space (liquidity, volatility,
spread). A cold instrument is assigned to its nearest centroid, and we expose the
cluster's mean parameter set as a prior so thin-history names still get a sensible
recommendation.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from routetune.features.pipeline import cluster_features
from routetune.models import InstrumentFeatures, ParamSet


class InstrumentClusterer:
    def __init__(self, n_clusters: int = 3, seed: int = 0) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        self._priors: dict[int, ParamSet] = {}

    def fit(self, instruments: list[InstrumentFeatures]) -> "InstrumentClusterer":
        x = np.vstack([cluster_features(i) for i in instruments])
        xs = self.scaler.fit_transform(x)
        self.kmeans.fit(xs)
        return self

    def predict(self, inst: InstrumentFeatures) -> int:
        xs = self.scaler.transform(cluster_features(inst).reshape(1, -1))
        return int(self.kmeans.predict(xs)[0])

    def set_prior(self, cluster_id: int, prior: ParamSet) -> None:
        self._priors[cluster_id] = prior

    def prior(self, cluster_id: int) -> ParamSet:
        return self._priors[cluster_id]

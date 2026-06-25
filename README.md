# RouteTune-ML

Learns the right **SOR execution parameters per instrument and market regime**,
from a decade of TCA. Quod's smart order router exposes 470+ parameters; setting
them well per name is exactly the kind of high-dimensional tuning that doesn't
scale by hand.

Two ideas do the work:

1. **Amortised optimisation.** Rather than run a slow optimiser at trade time, we
   train a gradient-boosted regressor to *imitate* a cost-model optimiser. The
   model maps `instrument features + regime → parameter vector` in microseconds,
   so recommendations are pre-trade-fast.
2. **Cold-start via clustering.** Thinly-traded names have too little history to
   train on. We cluster the liquid universe in feature space and let a new or
   illiquid instrument borrow its cluster's prior, shrinking towards it in
   proportion to how little history it has.

```
   instrument stats ─► features/pipeline ─► clustering ─┐
                                   │                     │ cluster prior (cold-start)
                                   ▼                     ▼
                          optimizer/param_model ──► recommended ParamSet
                                   │                     │
                                   ▼                     ▼
                          backtest/shortfall  ◄── desk defaults
                                   │
                                   ▼
                       implementation-shortfall improvement (bps)
```

## What's real here

- `backtest/shortfall.py` — a parametric execution cost model with the classic
  **market-impact vs timing-risk** trade-off, so parameters genuinely move cost
  and the optimal participation depends on volatility/regime.
- `data/instrument_store.py` — generates training labels by optimising that cost
  model per (instrument, regime); the regressor learns to reproduce it.
- `clustering/instrument_cluster.py` — standardised KMeans with nearest-centroid
  cold-start assignment.
- `optimizer/param_model.py` — multi-output GBT with cluster-prior shrinkage for
  low-history names.

## Quick start

```bash
make install
make train            # fit clustering + param model on the synthetic universe
make recommend INST=ALTEN REGIME=volatile
make test
docker compose up     # serves recommend_params over MCP
```

## Status

Reference skeleton. The ML pipeline, clustering, optimiser and backtest are real
and run offline on a synthetic universe. `# INTEGRATION:` markers show where the
real TCA warehouse and label history plug in.

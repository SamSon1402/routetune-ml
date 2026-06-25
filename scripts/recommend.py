"""CLI: recommend parameters for one instrument + regime."""
from __future__ import annotations

import argparse

from routetune.data.instrument_store import get_instrument
from routetune.models import Regime
from routetune.optimizer.param_model import recommend_with_guardrail, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instrument", required=True)
    parser.add_argument("--regime", default="calm", choices=[r.value for r in Regime])
    args = parser.parse_args()

    model = train()
    inst = get_instrument(args.instrument)
    rec = recommend_with_guardrail(model, inst, Regime(args.regime))

    print(f"\n{inst.ticker} ({inst.name}) · regime={rec.regime.value} · cluster #{rec.cluster_id}"
          f"{'  [cold-start]' if rec.cold_start else ''}")
    print("-" * 56)
    for k, v in rec.params.model_dump().items():
        print(f"  {k:<18} {v:>6.1f}")
    print("-" * 56)
    print(f"  expected shortfall  {rec.expected_shortfall_bps:>6.2f} bps")
    print(f"  improvement vs desk {rec.improvement_bps:>6.2f} bps\n")


if __name__ == "__main__":
    main()

"""FastMCP server exposing RouteTune to agents and the desk.

Tools:
    recommend_params(ticker, regime)  -> full recommendation + backtest
    cluster_of(ticker)                -> cluster id (introspection)

The model is trained once at process start. INTEGRATION: load a persisted
artifact (joblib) refreshed nightly from the TCA warehouse instead.
"""
from __future__ import annotations

import argparse

from fastmcp import FastMCP

from routetune.data.instrument_store import get_instrument
from routetune.models import Regime
from routetune.optimizer.param_model import RouteTuneModel, recommend_with_guardrail, train

mcp = FastMCP("routetune")
_MODEL: RouteTuneModel = train()


@mcp.tool()
def recommend_params(ticker: str, regime: str = "calm") -> dict:
    """Recommend SOR parameters for an instrument in a given market regime."""
    inst = get_instrument(ticker)
    return recommend_with_guardrail(_MODEL, inst, Regime(regime)).model_dump()


@mcp.tool()
def cluster_of(ticker: str) -> dict:
    """Return the instrument's cluster id and whether it uses the cold-start path."""
    inst = get_instrument(ticker)
    return {"ticker": ticker, "cluster_id": _MODEL.clusterer.predict(inst),
            "cold_start": inst.is_cold}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"])
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    mcp.run(transport="sse", port=args.port) if args.transport == "sse" else mcp.run()


if __name__ == "__main__":
    main()

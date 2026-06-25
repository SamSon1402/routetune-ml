"""Runtime configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path(os.getenv("ROUTETUNE_MODEL_DIR", "artifacts"))
    transport: str = os.getenv("ROUTETUNE_TRANSPORT", "stdio")
    n_clusters: int = int(os.getenv("ROUTETUNE_N_CLUSTERS", "3"))
    # Below this many days of history, an instrument is "cold" and shrinks to its
    # cluster prior.
    cold_history_days: int = int(os.getenv("ROUTETUNE_COLD_DAYS", "504"))


settings = Settings()

"""Fit clustering + the param model and persist artifacts."""
from __future__ import annotations

import joblib

from routetune.config import settings
from routetune.optimizer.param_model import train


def main() -> None:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    model = train()
    path = settings.model_dir / "routetune.joblib"
    joblib.dump(model, path)
    print(f"trained RouteTune model -> {path}")


if __name__ == "__main__":
    main()

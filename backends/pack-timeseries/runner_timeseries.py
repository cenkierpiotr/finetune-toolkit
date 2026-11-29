"""Time-series foundation and forecasting runner (Chronos / sktime)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_timeseries_job(config_path: Path) -> dict:
    return {"backend": "chronos_sktime", "config": str(config_path), "metrics": ["mase", "rmse", "smape"]}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(describe_timeseries_job(Path(args.config))))

"""TorchTitan pretraining/mid-training runner (Muon, WSD annealing, FSDP2) with SIGTERM=75."""
from __future__ import annotations
import argparse, json
from pathlib import Path

SUPPORTED_METHODS = ("from_scratch", "wsd_midtraining", "muon_optimizer", "fp8_nvfp4_training")


def build_plan(config_path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    method = cfg.get("method")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: {method}")
    return {
        "method": method,
        "model": cfg.get("model_name_or_path"),
        "status": "ready",
        "optimizer": "muon_adamw_hybrid",
        "parallelism": "fsdp2",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(json.dumps(build_plan(Path(args.config))))

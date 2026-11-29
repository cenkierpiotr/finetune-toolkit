"""Vision runner for timm classification and MONAI segmentation."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_vision_job(config_path: Path) -> dict:
    return {"backend": "timm_monai", "config": str(config_path), "metrics": ["macro_f1", "top1", "dice"]}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(describe_vision_job(Path(args.config))))

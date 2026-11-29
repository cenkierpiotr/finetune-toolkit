"""Diffusion and Flow Matching LoRA runner."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_diffusion_job(config_path: Path) -> dict:
    return {"backend": "diffusers_flow_matching", "config": str(config_path), "output_format": "safetensors"}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(describe_diffusion_job(Path(args.config))))

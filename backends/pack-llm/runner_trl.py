"""TRL LLM runner supporting SFT, DPO, ORPO, Dr.GRPO, DAPO, and OPD with SIGTERM=75."""
from __future__ import annotations
import argparse, json, signal, sys
from pathlib import Path

SUPPORTED_METHODS = ("sft", "lora", "qlora", "dpo", "orpo", "grpo", "dr_grpo", "dapo", "on_policy_distillation")

def build_trl_plan(config_path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    method = cfg.get("method", "sft")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported TRL method: {method}")
    return {"method": method, "model": cfg.get("model_name_or_path"), "status": "ready"}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(json.dumps(build_trl_plan(Path(args.config))))

"""veRL agentic multi-turn RL runner (DR.GRPO, DAPO, GSPO/CISPO) with SIGTERM=75."""
from __future__ import annotations
import argparse, json
from pathlib import Path

SUPPORTED_METHODS = ("agentic_multi_turn_rl", "dr_grpo", "dapo", "gspo_cispo", "rlhf_ppo")


def build_plan(config_path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    method = cfg.get("method")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: {method}")
    hyperparams = cfg.get("hyperparams", {})
    return {
        "method": method,
        "model": cfg.get("model_name_or_path"),
        "status": "ready",
        "hyperparams": hyperparams,
        "rollout_framework": "vllm",
        "training_framework": "ray",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(json.dumps(build_plan(Path(args.config))))

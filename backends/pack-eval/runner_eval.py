"""Beyond-loss evaluation runner (Inspect AI / Lighteval / EvalPlus)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from mltk.evaluators.domain_eval import evaluate_run_dir

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    args = p.parse_args()
    print(evaluate_run_dir(Path(args.run_dir)).model_dump_json(indent=2))

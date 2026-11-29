"""Isolated runner for weight-free DSPy/GEPA optimization."""
from __future__ import annotations
import sys
from pathlib import Path
from mltk.adapters._runner_dspy import run_dspy_optimization

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    args = p.parse_args()
    run_dspy_optimization(Path(args.run_dir))

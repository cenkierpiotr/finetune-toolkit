"""Data curation, MinHash dedup, PII NER, and synthetic generation runner."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from mltk.synthetic import generate_synthetic_dataset

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", default="sft", choices=["sft", "dpo"])
    args = p.parse_args()
    res = generate_synthetic_dataset(Path(args.input), Path(args.out), mode=args.mode)
    print(res.model_dump_json(indent=2))

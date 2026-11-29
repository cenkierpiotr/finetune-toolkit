"""Embeddings and reranker training runner (InfoNCE / MultipleNegativesRankingLoss)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_embeddings_job(config_path: Path) -> dict:
    return {"backend": "sentence_transformers", "config": str(config_path), "metrics": ["ndcg_at_10", "mrr"]}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(describe_embeddings_job(Path(args.config))))

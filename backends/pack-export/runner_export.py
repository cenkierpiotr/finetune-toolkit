"""Compression, quantization, and post-quantization regression runner."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_export_tools() -> dict:
    return {"quantizers": ["torchao", "llmcompressor", "onnxruntime", "gguf"]}

if __name__ == "__main__":
    print(json.dumps(describe_export_tools()))

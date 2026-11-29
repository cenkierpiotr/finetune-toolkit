"""Isolated runner for Tabular GBDT / AutoML / TabPFN."""
from __future__ import annotations
import sys
from mltk.adapters._runner_tabular import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

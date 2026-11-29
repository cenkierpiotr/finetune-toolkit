# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned

- Additional training method packs and runners.
- More domain evaluators for the experiment loop.
- Broader hardware smoke tests (AMD ROCm, Apple MPS).

## [1.1.0] - 2026-11-30

### Changed

- Rename: ml-training-kit → finetune-toolkit. Device selection (auto/cpu/cuda), pyyaml deps fix in 5 packs, CI hardening (permissions, SHA pins, cache, concurrency, matrix 3.12+3.13), example dataset files, HELP.md step 0 and e2e path, secret scanner extended (+9 patterns, key files), README badges and comparison table, LICENSE MIT.

## [0.1.0] - 2026-11-30

### Added

- Initial public release of ml-training-kit.
- 23 CLI commands under `mltk`: doctor, catalog, select, dataset-eval, plan, train, resume-test, export, secret-scan, e2e, adapters, frameworks, run, loop, eject, matrix, decontaminate, synthesize, eval, quantize, launch, hpo, status.
- 12 registered adapters (dspy_gepa, tabular_gbdt, trl_llm, vision_timm, agentic_rl_verl, pretrain_torchtitan, robotics_lerobot, graph_sciml, audio_whisper, diffusion_flow, embeddings_st, timeseries_chronos).
- 15 domain packs in `backends/pack-*` with runners and GPU-only recipes.
- Data quality gates: schema, missing values, duplicates, near duplicates, split leaks (including group and time based), class distribution, and PII pattern checks.
- Decontamination gate based on MinHash-LSH that detects evaluation question leakage into training data.
- Quantization with a metric regression gate (int8, TorchAO) that refuses to export a degraded model.
- Training supervisor with flock locking, SIGTERM handling (exit code 75 for pause), and a stop-loss guard.
- Atomic checkpoints with full resume state: weights, optimizer, scheduler, RNG states, data position, best metric, and data/config fingerprints.
- Plan launchers for SkyPilot, Slurm, and local execution; nothing paid is ever started automatically.
- HPO loop with Optuna and a deterministic grid fallback.
- Autonomous experiment loop with KEEP/REVERT decisions per iteration.
- HELP.md, a beginner tutorial covering the full repository workflow.
- CI on GitHub Actions running the test suite, the secret scanner, and the method matrix build.
- 139 automated tests.

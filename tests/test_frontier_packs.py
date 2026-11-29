"""Testy Frontier Packow (Etap 3): runnery veRL/TorchTitan/LeRobot/Graph-SciML + integracja runtime."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from mltk.runtime import resolve_runtime_command

ROOT = Path(__file__).resolve().parents[1]

RUNNERS = {
    "pack-agentic-rl": ("runner_verl.py", ("dapo", "dr_grpo", "gspo_cispo", "rlhf_ppo", "agentic_multi_turn_rl"), "zla_metoda"),
    "pack-pretrain": ("runner_torchtitan.py", ("from_scratch", "wsd_midtraining", "muon_optimizer", "fp8_nvfp4_training"), "zla_metoda"),
    "pack-robotics": ("runner_lerobot.py", ("vla_robotics", "behavioral_cloning", "dagger"), "zla_metoda"),
    "pack-graph-sciml": ("runner_graph_sciml.py", ("graph_neural_networks", "physics_informed_pinn", "causal_ml", "bayesian_probabilistic_ml"), "zla_metoda"),
}


def _load(pack_dir: str, runner_file: str):
    path = ROOT / "backends" / pack_dir / runner_file
    spec = importlib.util.spec_from_file_location(f"mltk_test_{pack_dir}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frontier_pack_runners_accept_declared_methods(tmp_path: Path) -> None:
    for pack_dir, (runner_file, methods, _) in RUNNERS.items():
        module = _load(pack_dir, runner_file)
        for method in methods:
            cfg = tmp_path / f"{pack_dir}.yaml"
            cfg.write_text(
                f"method: {method}\nmodel_name_or_path: dummy-model\n",
                encoding="utf-8",
            )
            plan = module.build_plan(cfg)
            assert plan["method"] == method
            assert plan["model"] == "dummy-model"
            assert plan["status"] == "ready"


def test_frontier_pack_runners_reject_unknown_method(tmp_path: Path) -> None:
    for pack_dir, (runner_file, _, bad) in RUNNERS.items():
        module = _load(pack_dir, runner_file)
        cfg = tmp_path / f"bad_{pack_dir}.yaml"
        cfg.write_text(f"method: {bad}\n", encoding="utf-8")
        try:
            module.build_plan(cfg)
            raise AssertionError(f"{pack_dir} przyjal nieznana metode")
        except ValueError:
            pass


def test_frontier_pack_runner_specifics(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("method: dapo\nmodel_name_or_path: m\nhyperparams:\n  kl: 0.05\n", encoding="utf-8")
    verl = _load("pack-agentic-rl", "runner_verl.py")
    plan = verl.build_plan(cfg)
    assert plan["rollout_framework"] == "vllm"
    assert plan["training_framework"] == "ray"
    assert plan["hyperparams"] == {"kl": 0.05}

    cfg.write_text("method: from_scratch\n", encoding="utf-8")
    tt = _load("pack-pretrain", "runner_torchtitan.py")
    plan = tt.build_plan(cfg)
    assert plan["optimizer"] == "muon_adamw_hybrid"
    assert plan["parallelism"] == "fsdp2"

    cfg.write_text("method: behavioral_cloning\n", encoding="utf-8")
    lr = _load("pack-robotics", "runner_lerobot.py")
    plan = lr.build_plan(cfg)
    assert plan["eval_env_seeds"] == "fixed"

    cfg.write_text("method: physics_informed_pinn\n", encoding="utf-8")
    gs = _load("pack-graph-sciml", "runner_graph_sciml.py")
    plan = gs.build_plan(cfg)
    assert plan["cpu_only"] is True


def test_frontier_packs_pyproject_and_recipe_exist() -> None:
    for pack_dir in RUNNERS:
        pack_path = ROOT / "backends" / pack_dir
        assert (pack_path / "pyproject.toml").is_file(), pack_dir
        assert (pack_path / "recipe.yaml").is_file(), pack_dir
        pyproject = (pack_path / "pyproject.toml").read_text(encoding="utf-8")
        assert "dependencies" in pyproject, pack_dir


def test_runtime_uv_resolution_for_frontier_packs() -> None:
    for pack_dir in RUNNERS:
        spec = resolve_runtime_command(
            f"uv:backends/{pack_dir}",
            ["python", "runner.py", "--config", "x.yaml"],
            repo_root=ROOT,
        )
        assert spec.kind == "uv"
        # pyproject istnieje dla wszystkich 4; dostepnosc zalezy od uv w PATH.
        assert spec.target == f"backends/{pack_dir}"


def test_frontier_pack_runner_cli_smoke(tmp_path: Path) -> None:
    import subprocess

    cfg = tmp_path / "cli.yaml"
    cfg.write_text("method: muon_optimizer\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "backends/pack-pretrain/runner_torchtitan.py"), "--config", str(cfg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    payload = json.loads(proc.stdout)
    assert payload["status"] == "ready"

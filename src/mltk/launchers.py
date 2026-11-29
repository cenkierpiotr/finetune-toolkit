"""Launchery chmurowe/klastrowe (Etap 2B): SkyPilot / Slurm / local.

Zasada bezpieczenstwa: mltk NIGDY sam nie startuje nic platnego. Ten modul
tylko generuje pliki uruchomieniowe (YAML SkyPilot, skrypt sbatch) i plan
z wyraźnym oznaczeniem dostepnosci backendu. Start chmurowy zawsze wymaga
jawnej decyzji czlowieka i twardego limitu kosztu (patrz supervisor i
StopLossPolicy.max_cost_usd).
"""

from __future__ import annotations

import importlib.util
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class LaunchPlan(BaseModel):
    """Plan uruchomienia zadania treningowego na wybranym backendzie."""

    schema_version: str = "1.0"
    backend: str
    available: bool
    requires_gpu: bool = False
    instance_type: str | None = None
    cost_note: str | None = None
    script_path: str = ""
    config_path: str = ""
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def available_backends() -> list[dict[str, Any]]:
    """Lista backendow uruchomieniowych z dostepnoscia."""
    return [
        {
            "backend": "skypilot",
            "available": importlib.util.find_spec("sky") is not None,
            "note": "AWS/GCP/Azure/Lambda/RunPod; sky launch",
        },
        {
            "backend": "slurm",
            "available": shutil.which("sbatch") is not None,
            "note": "klastry HPC; sbatch + salloc",
        },
        {
            "backend": "local",
            "available": True,
            "note": "biezacy host; bez chmury",
        },
    ]


def _render_skypilot_yaml(
    run_dir: Path,
    instance_type: str,
    hours_budget_s: float,
    adapter_command: str,
) -> str:
    """Renderuje task YAML dla SkyPilot (prosty szablon tekstowy)."""
    cloud = "aws" if (instance_type[:1] in ("p", "g") and "." in instance_type) else "lambda"
    max_wall_s = int(hours_budget_s)
    return f"""# Task SkyPilot wygenerowany przez mltk (backend: skypilot)
# Katalog biegu lokalnie: {run_dir}
# UWAGA: start tego pliku to start platnej instancji; wymagana zgoda i limit USD.

envs:
  MLTK_RUN_ID: {run_dir.name}
  MLTK_MAX_WALL_S: {max_wall_s}

setup:
  - pip install uv

run: bash -c 'cd /root/run && uv sync && {adapter_command}'

resources:
  cloud: {cloud}
  instance_type: {instance_type}
  region: us-east-1
"""


def _render_slurm_script(
    run_dir: Path,
    partition: str,
    adapter_command: str,
    hours_budget_s: float,
) -> str:
    """Renderuje skrypt sbatch dla klastra Slurm."""
    minutes = max(1, math.ceil(hours_budget_s / 60.0))
    return f"""#!/bin/bash
#SBATCH -J mltk-run
#SBATCH -p {partition}
#SBATCH -t {minutes}
#SBATCH --mem=64G
#SBATCH -G 1
#SBATCH -o %x-%j.out

source ~/.bashrc
cd {run_dir}
{adapter_command}
"""


def make_launch_plan(
    run_dir: Path | str,
    adapter_command: list[str],
    backend: str = "skypilot",
    instance_type: str | None = None,
    partition: str = "gpu",
    hours_budget_s: float = 3600.0,
    requires_gpu: bool = True,
) -> LaunchPlan:
    """Generuje plan i pliki uruchomieniowe dla wybranego backendu.

    Pliki zapisuja sie ZAWSZE (nawet gdy backend niedostepny), zeby plan
    mozna bylo przejrzec i uruchomic recznie po instalacji narzedzia.
    """
    run_dir = Path(run_dir)
    launch_dir = run_dir / "launch"
    launch_dir.mkdir(parents=True, exist_ok=True)
    cmd_str = " ".join(adapter_command)

    if backend == "skypilot":
        it = instance_type or "g5.2xlarge"
        yaml_path = launch_dir / "skypilot_task.yaml"
        yaml_path.write_text(
            _render_skypilot_yaml(run_dir, it, hours_budget_s, cmd_str), encoding="utf-8"
        )
        sky_ok = importlib.util.find_spec("sky") is not None
        return LaunchPlan(
            backend=backend,
            available=sky_ok,
            requires_gpu=requires_gpu,
            instance_type=it,
            cost_note="Przed startem sprawdz cene: sky check " + str(yaml_path),
            script_path=str(yaml_path),
            config_path=str(yaml_path),
            warnings=[] if sky_ok else [
                "SkyPilot nie jest zainstalowany; zainstaluj: pip install skypilot, potem: sky launch " + str(yaml_path)
            ],
        )

    if backend == "slurm":
        script_path = launch_dir / "sbatch_run.sh"
        script_path.write_text(
            _render_slurm_script(run_dir, partition, cmd_str, hours_budget_s), encoding="utf-8"
        )
        script_path.chmod(0o755)
        slurm_ok = shutil.which("sbatch") is not None
        return LaunchPlan(
            backend=backend,
            available=slurm_ok,
            requires_gpu=requires_gpu,
            cost_note="Kolejka Slurm; sprawdz priorytet konta: sinfo / sacct",
            script_path=str(script_path),
            config_path=str(script_path),
            warnings=[] if slurm_ok else [
                "sbatch nie znaleziony w PATH; szablon zapisany do " + str(script_path)
            ],
        )

    if backend == "local":
        return LaunchPlan(
            backend=backend,
            available=True,
            requires_gpu=requires_gpu,
            cost_note=None,
            script_path="",
            config_path=str(run_dir),
            warnings=[],
        )

    return LaunchPlan(
        backend=backend,
        available=False,
        requires_gpu=requires_gpu,
        warnings=[f"Nieznany backend '{backend}'. Dostepne: skypilot, slurm, local."],
    )

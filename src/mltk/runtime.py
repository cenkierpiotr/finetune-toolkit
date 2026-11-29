"""Izolacja srodowisk uruchomieniowych uv/OCI oraz sanityzacja zmiennych srodowiskowych."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Literal

from pydantic import BaseModel, Field

_SENSITIVE_ENV_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "WANDB_API_KEY",
    "RUNPOD_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
)


class RuntimeSpec(BaseModel):
    """Rozwiazana konfiguracja uruchomienia komendy backendu w izolacji."""

    kind: Literal["uv", "oci", "local"]
    target: str
    command: list[str]
    available: bool
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)


def sanitize_env(
    base_env: dict[str, str],
    allow_keys: tuple[str, ...] = (),
) -> dict[str, str]:
    """Kopiuje srodowisko usuwajac klucze API spoza jawnej listy dozwolonych."""
    allowed = set(allow_keys)
    return {
        k: v
        for k, v in base_env.items()
        if k in allowed or k not in _SENSITIVE_ENV_KEYS
    }


def resolve_runtime_command(
    runtime_env: str,
    inner_cmd: list[str],
    *,
    repo_root: Path | None = None,
    run_dir: Path | None = None,
    prefer_isolated: bool = False,
    use_gpu: bool = False,
) -> RuntimeSpec:
    """Tlumaczy deklaracje runtime_env (uv:/oci:) na finalna komende uruchomienia."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    warnings: list[str] = []

    if runtime_env.startswith("uv:"):
        rel_path = runtime_env[len("uv:") :].strip()
        proj_dir = root / rel_path
        uv_bin = shutil.which("uv")
        has_pyproject = (proj_dir / "pyproject.toml").is_file()
        available = bool(uv_bin) and has_pyproject

        if prefer_isolated and available:
            return RuntimeSpec(
                kind="uv",
                target=rel_path,
                command=["uv", "run", "--project", str(proj_dir), *inner_cmd],
                available=True,
                fallback_used=False,
            )

        if prefer_isolated and not available:
            warnings.append(
                f"Brak uv lub {proj_dir / 'pyproject.toml'}; uzyto biezacego interpretera."
            )
        elif not has_pyproject:
            warnings.append(f"Brak definicji srodowiska {proj_dir / 'pyproject.toml'}.")

        return RuntimeSpec(
            kind="uv",
            target=rel_path,
            command=list(inner_cmd),
            available=available,
            fallback_used=True,
            warnings=warnings,
        )

    if runtime_env.startswith("oci:"):
        image = runtime_env[len("oci:") :].strip()
        engine = shutil.which("docker") or shutil.which("podman")
        cmd: list[str] = [engine or "docker", "run", "--rm"]
        if use_gpu:
            cmd.extend(["--gpus", "all"])
        if run_dir is not None:
            cmd.extend(["-v", f"{Path(run_dir).resolve()}:/workspace/run"])
        cmd.append(image)
        cmd.extend(inner_cmd)
        if engine is None:
            warnings.append(f"Brak docker/podman w PATH dla obrazu '{image}'.")
        return RuntimeSpec(
            kind="oci",
            target=image,
            command=cmd,
            available=engine is not None,
            fallback_used=False,
            warnings=warnings,
        )

    return RuntimeSpec(
        kind="local",
        target=runtime_env,
        command=list(inner_cmd),
        available=True,
        fallback_used=False,
    )

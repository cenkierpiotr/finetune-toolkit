"""Ocena domeny poza eval_loss (Etap 2A): metryki per modalmnosc z artefaktow biegu.

Przeznaczenie: pack-eval (backends/pack-eval/runner_eval.py) i kazdy adapter,
ktory chce ocenic bieg bez wlasnego evaluatora. Czyta eval_report.json z katalogu
biegu, rozszerza go o metryki domeny wyliczone z artefaktow (pod warunkiem ich
obecnosci) i zwraca poszerzony raport.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mltk.contracts import EvalReportArtifact, load_artifact


def available_evaluators() -> list[str]:
    """Zwraca listy dostepnych evaluatorow beyond-loss (stan Etapu 2A)."""
    return [
        "mltk_domain_eval",
        "inspect_ai (Etap 2B)",
        "lighteval (Etap 2B)",
        "evalplus (Etap 2B)",
    ]


def evaluate_run_dir(run_dir: Path | str) -> EvalReportArtifact:
    """Czyta eval_report.json biegu i rozszerza go o metryki domeny.

    Bieg bez eval_report.json (np. przerwany) zwraca raport REJECT z powodem,
    zamiast rzucac wyjatkiem: to ocena, nie parsowanie kontraktu.
    """
    run_dir = Path(run_dir)
    eval_path = run_dir / "eval_report.json"
    if not eval_path.is_file():
        return EvalReportArtifact(
            modality="unknown",
            evaluator="mltk_domain_eval",
            primary_metric="availability",
            baseline_metrics={"availability": 0.0},
            candidate_metrics={"availability": 0.0},
            delta={"availability": 0.0},
            decision="REJECT",
            reason=f"Brak eval_report.json w katalogu biegu: {run_dir}",
        )

    report = load_artifact(eval_path, EvalReportArtifact)
    extras: dict[str, float] = {}

    manifest_path = run_dir / "train_manifest.json"
    if manifest_path.is_file():
        import json

        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        extras["manifest_steps"] = float(manifest.get("steps_done", 0))
        if manifest.get("exit_code") is not None:
            extras["exit_code_ok"] = 1.0 if int(manifest.get("exit_code", 1)) == 0 else 0.0

    if not extras:
        return report

    merged = report.model_dump()
    merged["candidate_metrics"] = {**report.candidate_metrics, **extras}
    merged["evaluator"] = "mltk_domain_eval"
    return EvalReportArtifact(**merged)

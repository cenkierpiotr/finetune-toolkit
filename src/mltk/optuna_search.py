"""Loop v2 (Etap 2B): wyszukiwanie hiperparametrow przez Optuna.

Optuna nie jest zaleza: gdy brak biblioteki, modul fallbackiem przechodzi
deterministyczna siatke (kartezjanski iloczyn punktow low/mid/high), wiec
petla eksperymentalna dziala zawsze, a instalacja optuny tylko poprawia
jakosc przeszukiwania. Sygnatura eval_fn: (params: dict) -> float.
"""

from __future__ import annotations

import itertools
import math
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

DEFAULT_SPACE: list[dict[str, Any]] = [
    {"name": "lr", "type": "float", "low": 1e-4, "high": 2e-3, "log": True},
    {"name": "max_steps", "type": "int", "low": 4, "high": 12},
    {"name": "batch_size", "type": "categorical", "choices": [2, 4]},
]

HpoEvalFn = Callable[[dict[str, Any]], float]


def available_backends() -> dict[str, bool]:
    """Dostepnosc silnikow HPO (optuna opcjonalny, grid zawsze)."""
    return {"optuna": find_spec("optuna") is not None, "grid": True}


def run_hpo_trial(trial_params: dict[str, Any], eval_fn: HpoEvalFn) -> float:
    """Pojedyncza proba: wywolaj eval_fn i zrzutuj wynik na float."""
    return float(eval_fn(trial_params))


def _build_grid(space: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministyczna siatka: 3 punkty na wymiar ciagly, wszystkie kategorie."""
    names: list[str] = []
    value_lists: list[list[Any]] = []
    for p in space:
        names.append(p["name"])
        if p["type"] == "float":
            low, high = float(p["low"]), float(p["high"])
            mid = math.sqrt(low * high) if p.get("log") else (low + high) / 2
            value_lists.append([low, mid, high])
        elif p["type"] == "int":
            low_i, high_i = int(p["low"]), int(p["high"])
            value_lists.append([low_i, (low_i + high_i) // 2, high_i])
        else:
            value_lists.append(list(p["choices"]))
    return [dict(zip(names, combo)) for combo in itertools.product(*value_lists)]


def _suggest_params(trial: Any, space: list[dict[str, Any]]) -> dict[str, Any]:
    """Tlumaczy deklaratywna przestrzen na suggest_* Optuny."""
    params: dict[str, Any] = {}
    for p in space:
        if p["type"] == "float":
            params[p["name"]] = trial.suggest_float(p["name"], p["low"], p["high"], log=p.get("log", False))
        elif p["type"] == "int":
            params[p["name"]] = trial.suggest_int(p["name"], p["low"], p["high"])
        else:
            params[p["name"]] = trial.suggest_categorical(p["name"], p["choices"])
    return params


def _summarize(
    backend: str,
    trials: list[dict[str, Any]],
    direction: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Buduje wspolny format wyniku HPO dla obu backendow."""
    best_params: dict[str, Any] = {}
    best_value = float("inf") if direction == "minimize" else float("-inf")
    if trials:
        best = min(trials, key=lambda x: x["value"]) if direction == "minimize" else max(trials, key=lambda x: x["value"])
        best_params, best_value = best["params"], best["value"]
    result: dict[str, Any] = {
        "backend": backend,
        "n_trials": len(trials),
        "best_params": best_params,
        "best_value": best_value,
        "trials": trials,
        "direction": direction,
    }
    if error:
        result["error"] = error
    return result


def _optuna_path(
    eval_fn: HpoEvalFn,
    n_trials: int,
    space: list[dict[str, Any]],
    seed: int,
    direction: str,
    storage_path: Path | str | None,
) -> dict[str, Any]:
    """Przeszukiwanie TPE przez Optuna (lazy import)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{storage_path}" if storage_path is not None else None
    study = optuna.create_study(
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=seed),
        storage=storage,
        study_name="mltk-hpo",
    )

    error: str | None = None
    try:
        study.optimize(
            lambda trial: run_hpo_trial(_suggest_params(trial, space), eval_fn),
            n_trials=n_trials,
        )
    except Exception as exc:  # noqa: BLE001 - zwracamy awarie w wyniku, nie wyjatkiem
        error = f"{type(exc).__name__}: {exc}"

    completed = [
        {"params": t.params, "value": float(t.value)}
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    return _summarize("optuna", completed, direction, error)


def _grid_path(eval_fn: HpoEvalFn, n_trials: int, space: list[dict[str, Any]], direction: str) -> dict[str, Any]:
    """Fallback: deterministyczna siatka bez zaleznosci."""
    trials: list[dict[str, Any]] = []
    for params in _build_grid(space)[:n_trials]:
        trials.append({"params": params, "value": run_hpo_trial(params, eval_fn)})
    return _summarize("grid", trials, direction)


def optuna_search(
    eval_fn: HpoEvalFn,
    n_trials: int = 8,
    space: list[dict[str, Any]] | None = None,
    seed: int = 42,
    direction: str = "minimize",
    storage_path: Path | str | None = None,
) -> dict[str, Any]:
    """Glowna funkcja HPO: Optuna (TPE) gdy dostepny, inaczej siatka.

    direction="minimize" szuka najmniejszej wartosci eval_fn (np. loss),
    "maximize" najwiekszej (np. accuracy). storage_path zapisuje study
    do SQLite, dzieki czemu przerwane HPO da sie wznowic bez utraty prob.
    """
    space = space if space is not None else DEFAULT_SPACE
    if find_spec("optuna") is not None:
        return _optuna_path(eval_fn, n_trials, space, seed, direction, storage_path)
    return _grid_path(eval_fn, n_trials, space, direction)

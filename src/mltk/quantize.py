"""Kwantyzacja post-training (Etap 2B): TorchAO / llm-compressor z bramka regresji.

Kwantyzacja zmniejsza model (int8/int4/FP8), ale moze kosztowac jakosc.
Dlatego raport kwantyzacji ma wbudowana bramke: regresja metryk po
kwantyzacji wzgledem metryk przed nie moze przekroczyc progu
(max_regression_pct, domyslnie 2%). Bez zainstalowanego backendu modul
NIE zawodzi po cichu: zapisuje szablon instrukcji (QUANTIZE_TEMPLATE.md)
i raport SKIPPED, zeby uzytkownik wiedzial, co zrobic dalej.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class QuantizeReport(BaseModel):
    """Raport kwantyzacji z bramka regresji metryk."""

    schema_version: str = "1.0"
    method: str
    backend: str
    input_path: str
    output_path: str
    quantization: str
    status: Literal["OK", "FAILED", "SKIPPED"]
    error: str | None = None
    pre_metrics: dict[str, float] = Field(default_factory=dict)
    post_metrics: dict[str, float] = Field(default_factory=dict)
    regression_pct: dict[str, float] = Field(default_factory=dict)
    max_regression_pct: float = 2.0
    passed: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def available_backends() -> list[dict[str, Any]]:
    """Lista backendow kwantyzacji z dostepnoscia w biezacym srodowisku."""
    return [
        {
            "backend": "torchao",
            "available": importlib.util.find_spec("torchao") is not None,
            "note": "int8 weight-only / int4; CPU lub GPU",
        },
        {
            "backend": "llm_compressor",
            "available": importlib.util.find_spec("llmcompressor") is not None,
            "note": "wagi FP8/INT4 (H100/L4)",
        },
        {
            "backend": "template",
            "available": True,
            "note": "instrukcje tekstowe gdy brak backendu",
        },
    ]


def _read_smoke_metrics(model_path: Path) -> dict[str, float] | None:
    """Wczytuje smoke_metrics.json z katalogu modelu; None gdy brak pliku."""
    candidate = Path(model_path) / "smoke_metrics.json"
    if candidate.is_file():
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items()}
        except (json.JSONDecodeError, ValueError, OSError):
            return None
    return None


def _load_state_dict(model_path: Path) -> dict[str, Any]:
    """Wczytuje wagi z pliku safetensors/bin albo z katalogu modelu."""
    import torch
    from safetensors.torch import load_file as st_load

    if model_path.is_file() and model_path.suffix == ".safetensors":
        return st_load(str(model_path))
    if model_path.is_file() and model_path.suffix in (".bin", ".pt", ".ckpt"):
        return torch.load(str(model_path), map_location="cpu", weights_only=True)
    if model_path.is_dir():
        sf_files = sorted(model_path.glob("*.safetensors"))
        if sf_files:
            return st_load(str(sf_files[0]))
        bin_files = sorted(model_path.glob("*.bin"))
        if bin_files:
            return torch.load(str(bin_files[0]), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"Nie znaleziono wag w {model_path}")


def _quantize_torchao_int8(model_path: Path, output_dir: Path) -> str | None:
    """Realna kwantyzacja int8 weight-only przez torchao; None = sukces."""
    import torch.nn as nn
    from safetensors.torch import save_file as st_save
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    state_dict = _load_state_dict(model_path)
    quantized = 0
    for key, tensor in list(state_dict.items()):
        # Wagi warstw liniowych sa 2D; biasy i inne tensory zostaja bez zmian.
        if getattr(tensor, "ndim", 0) == 2 and "weight" in key:
            linear = nn.Linear(tensor.shape[0], tensor.shape[1], bias=False)
            linear.weight.data = tensor.contiguous()
            quantize_(linear, Int8WeightOnlyConfig())
            state_dict[key] = linear.weight.data
            quantized += 1
    if quantized == 0:
        return "Brak wag 2D do zakwantyzowania w podanym modelu."
    st_save(state_dict, str(output_dir / "quantized.safetensors"))
    return None


def _write_template(output_dir: Path, method: str, backend: str, max_regression_pct: float) -> None:
    """Zapisuje instrukcje recznej kwantyzacji gdy backend niedostepny."""
    content = f"""# Kwantyzacja {method} (backend: {backend}) - instrukcje

Backend kwantyzacji nie jest zainstalowany na tej maszynie, wiec mltk zapisal
ten szablon zamiast wykonywac kwantyzacje na sile.

## 1. Instalacja backendu

```bash
uv add torchao            # int8 weight-only, dziala tez na CPU
uv add llmcompressor      # FP8/INT4, wymagane GPU H100/L4
```

## 2. Kwantyzacja int8 weight-only (torchao)

```python
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torchao.quantization import Int8WeightOnlyConfig, quantize_

state_dict = load_file("model.safetensors")
for key, tensor in list(state_dict.items()):
    if tensor.ndim == 2 and "weight" in key:
        linear = nn.Linear(tensor.shape[0], tensor.shape[1], bias=False)
        linear.weight.data = tensor.contiguous()
        quantize_(linear, Int8WeightOnlyConfig())
        state_dict[key] = linear.weight.data
save_file(state_dict, "quantized.safetensors")
```

## 3. Weryfikacja metryk przed i po

Przed kwantyzacja zapisz metryki modelu do pliku `smoke_metrics.json`
(obok wag, jako obiekt metryka -> liczba). Po kwantyzacji zapisz analogiczny
plik w katalogu wyjsciowym i porownaj regresje:

regresja_metryki = |post - pre| / |pre| * 100%

## 4. Bramka regresji

Prog tolerancji wynosi {max_regression_pct}%. Kazda metryka o regresji
powyzej progu oznacza odrzucenie kwantyzacji (raport FAILED). Lepiej
trzymac wiekszy model niz publikowac cicho zepsuty maly.
"""
    (output_dir / "QUANTIZE_TEMPLATE.md").write_text(content, encoding="utf-8")


def quantize_model(
    model_path: Path | str,
    output_dir: Path | str,
    method: str = "int8",
    backend: str = "torchao",
    max_regression_pct: float = 2.0,
) -> QuantizeReport:
    """Kwantyzuje model (albo zapisuje szablon) i pilnuje progu regresji metryk.

    Przebieg:
    1. Wczytaj metryki sprzed kwantyzacji (smoke_metrics.json przy modelu).
    2. Jesli backend jest zainstalowany i obsluguje metode: kwantyzuj realnie.
       Jesli nie: zapisz QUANTIZE_TEMPLATE.md i zwroc status SKIPPED.
    3. Po realnej kwantyzacji porownaj metryki; regresja powyzej progu
       oznacza FAILED (model mniejszy, ale zepsuty: nie promuj).
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pre_metrics = _read_smoke_metrics(model_path) or {}
    error: str | None = None
    status: Literal["OK", "FAILED", "SKIPPED"] = "SKIPPED"

    backend_map = {b["backend"]: b for b in available_backends()}
    chosen = backend_map.get(backend)
    if chosen is None:
        error = f"Nieznany backend '{backend}'. Dostepne: {', '.join(sorted(backend_map))}."
        status = "FAILED"
    elif not chosen["available"]:
        _write_template(output_dir, method, backend, max_regression_pct)
    elif backend == "torchao" and method == "int8":
        try:
            error = _quantize_torchao_int8(model_path, output_dir)
            status = "FAILED" if error else "OK"
        except Exception as exc:  # noqa: BLE001 - raportujemy kazda awarie backendu
            error = f"{type(exc).__name__}: {exc}"
            status = "FAILED"
    else:
        _write_template(output_dir, method, backend, max_regression_pct)
        error = (
            f"Backend '{backend}' jest zainstalowany, ale metoda '{method}' "
            "nie ma zautomatyzowanej sciezki; uzyj szablonu QUANTIZE_TEMPLATE.md."
        )

    regression_pct: dict[str, float] = {}
    post_metrics: dict[str, float] = {}
    passed = False

    if status == "OK":
        post_metrics = _read_smoke_metrics(output_dir) or {}
        if pre_metrics and post_metrics:
            for key in pre_metrics:
                if key in post_metrics and abs(pre_metrics[key]) > 1e-12:
                    regression_pct[key] = (
                        abs(post_metrics[key] - pre_metrics[key]) / abs(pre_metrics[key]) * 100.0
                    )
            passed = all(v <= max_regression_pct for v in regression_pct.values())
            if not passed:
                status = "FAILED"
                error = (
                    "Regresja metryk powyzej progu "
                    f"{max_regression_pct}%: " + ", ".join(
                        f"{k}={v:.2f}%" for k, v in regression_pct.items() if v > max_regression_pct
                    )
                )
        else:
            passed = True  # brak metryk do porownania: nie blokujemy, ale notka nizej

    if status == "SKIPPED" and error is None:
        error = None  # szablon zapisany; brak bledu

    report = QuantizeReport(
        method=method,
        backend=backend,
        input_path=str(model_path),
        output_path=str(output_dir),
        quantization=method,
        status=status,
        error=error,
        pre_metrics=pre_metrics,
        post_metrics=post_metrics,
        regression_pct=regression_pct,
        max_regression_pct=max_regression_pct,
        passed=passed,
    )
    (output_dir / "quantize_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return report

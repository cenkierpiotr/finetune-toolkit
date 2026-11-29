"""Testy jednostkowe wyboru urzadzenia treningowego (resolve_device) bez uruchamiania treningu na GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mltk.trainer import TrainConfig, resolve_device


def test_default_config_uses_auto(tmp_path: Path) -> None:
    cfg = TrainConfig(run_dir=tmp_path, train_file=tmp_path / "t.jsonl", val_file=tmp_path / "v.jsonl")
    assert cfg.device == "auto"


def test_auto_without_cuda_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLTK_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    # Brak jawnej wartosci tez znaczy auto.
    assert resolve_device(None).type == "cpu"
    assert resolve_device().type == "cpu"


def test_auto_with_cuda_selects_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLTK_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_explicit_cpu_forces_cpu_even_with_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLTK_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cpu").type == "cpu"


def test_explicit_cuda_without_driver_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # Jawne cuda bez dostepnego drivera to blad, nie cichy fallback na cpu:
    # inaczej bledna konfiguracja treningu bylaby maskowana.
    monkeypatch.delenv("MLTK_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_env_mltk_device_overrides_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("MLTK_DEVICE", "cpu")
    # Wymuszenie cpu: env wygrywa nawet z config cuda.
    assert resolve_device("cuda").type == "cpu"
    # Wymuszenie cuda przez env bez drivera rowniez konczy sie bledem.
    monkeypatch.setenv("MLTK_DEVICE", "cuda")
    with pytest.raises(RuntimeError):
        resolve_device("cpu")


def test_env_mltk_device_cuda_with_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("MLTK_DEVICE", "cuda")
    assert resolve_device("cpu").type == "cuda"


def test_unknown_device_name_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLTK_DEVICE", raising=False)
    for bad in ("tpu", "cuda:0", "", "AUTOX"):
        if bad:
            with pytest.raises(ValueError):
                resolve_device(bad)


def test_env_value_is_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("MLTK_DEVICE", "  CPU ")
    assert resolve_device("cuda").type == "cpu"

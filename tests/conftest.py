"""Konfiguracja pytest: guard na srodowiska bez extras llm-cpu.

Testy importujace torch/transformers module-level (np. test_trainer_resume,
test_e2e_and_export, test_device_select) na czystym runnerze bez extras
llm-cpu konczyly kolekcje ImportError. Zamiast modyfikowac pliki testow,
conftest pomija kolekcje plikow, ktore faktycznie wymagaja ciezkiej
zaleznosci (wykrywanie inspekcja AST, nie lista na sztywno), a testom
odpalajacym torch w podprocesie dokleja skip.

W srodowisku z extras llm-cpu (CI, lokalny runner) nic nie jest pomijane.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent

# Zaleznosci opcjonalne (extras llm-cpu z pyproject.toml). Bez nich
# odpowiadajace pliki testow sa pomijane przy kolekcji, nie wybuchaja.
_OPTIONAL_DEPS = ("torch", "transformers", "trl", "peft", "accelerate")

# Testy importowane bezproblemowo, ale zalezne od extras llm-cpu
# (podproces torch albo exit code zalezy od zainstalowanych bibliotek).
# Plik: {nazwy testow}; doctor zwraca exit 1, gdy brakuje bibliotek z extras.
_SUBPROCESS_TORCH_TESTS = {
    "test_cli": {"test_cli_resume_test", "test_cli_doctor_json"},
}


def _has(module: str) -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # pragma: no cover - defensywnie
        return False


_MISSING_DEPS = frozenset(dep for dep in _OPTIONAL_DEPS if not _has(dep))


def _module_required_deps(source: str) -> set[str]:
    """Zwraca zaleznosci opcjonalne importowane module-level w pliku testu."""
    required: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover - zepsuty plik niech wyjdzie w kolekcji
        return set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _OPTIONAL_DEPS:
                    required.add(top)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in _OPTIONAL_DEPS and node.level == 0:
                required.add(top)
    return required


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Pomija pliki testow wymagajace brakujacych zaleznosci opcjonalnych.

    Wykrywanie przez AST: import module-level torch/transformers/... w pliku
    testu oznacza, ze bez tej zaleznosci kolekcja zakonczy sie ImportError.
    Importy wewnatrz funkcji sa celowo ignorowane (te sa lazy-guardowane
    w src/ i dzialaja w kazdym srodowisku).
    """
    if not _MISSING_DEPS:
        return None
    if collection_path.suffix != ".py" or collection_path.parent != TESTS_DIR:
        return None
    if collection_path.name == "conftest.py":
        return None
    try:
        source = collection_path.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover
        return None
    if _module_required_deps(source) & _MISSING_DEPS:
        return True
    return None


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip dla testow odpalajacych torch w podprocesie, gdy torch brakuje."""
    if "torch" not in _MISSING_DEPS:
        return
    skip_marker = pytest.mark.skip(
        reason="wymaga torch (extras llm-cpu): pip install -e '.[llm-cpu,dev]'"
    )
    for item in items:
        module_stem = getattr(item.module, "__name__", "")
        if item.name in _SUBPROCESS_TORCH_TESTS.get(module_stem, frozenset()):
            item.add_marker(skip_marker)

from __future__ import annotations

import re

import yaml
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_FILE = REPO_ROOT / ".github" / "workflows" / "ci.yml"
MATRIX_PAGE = REPO_ROOT / "docs" / "matrix.html"


def test_ci_workflow_file_exists_and_parses() -> None:
    assert CI_FILE.is_file(), "Plik .github/workflows/ci.yml nie istnieje"
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["jobs"], "Workflow nie definiuje zadania"


def test_ci_workflow_triggers_on_main() -> None:
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    triggers = data.get(True, data.get("on", {}))
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]


def test_ci_workflow_contains_required_steps() -> None:
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    steps = data["jobs"]["test"]["steps"]
    runs = [str(step.get("run", "")) for step in steps]
    uses = [str(step.get("uses", "")) for step in steps]

    assert any("pytest" in r for r in runs), "Workflow nie uruchamia pytest"
    assert any("secret_scan.py" in r for r in runs), "Workflow nie uruchamia skanera sekretow"
    assert any("matrix --format html" in r for r in runs), "Workflow nie generuje macierzy metod"
    assert any("upload-artifact" in u for u in uses), "Workflow nie wrzuca artefaktu matrix-page"


def test_ci_workflow_installs_llm_cpu_extras() -> None:
    """CI musi instalowac extras llm-cpu: bez niego testy trainera/e2e
    (import torch/transformers) lądują w skipach zamiast przejść."""
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    steps = data["jobs"]["test"]["steps"]
    runs = [str(step.get("run", "")) for step in steps]

    assert any("llm-cpu" in r for r in runs), (
        "Workflow nie instaluje extras llm-cpu z pyproject.toml"
    )
    # Osobne pip install poza -e ".[...]" moga rozjechac sie z pinami
    # z pyproject.toml; instalacja ma isc jednym poleceniem przez extras.
    assert not any(r.startswith("pip install pydantic") for r in runs), (
        "Zaleznosci bazowe maja wchodzic przez pip install -e ., nie osobna lista"
    )


def test_ci_workflow_permissions_and_concurrency() -> None:
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    permissions = data.get("permissions")
    assert permissions == {"contents": "read"}, (
        "Workflow musi ustawiac permissions: contents: read (zasada najmniejszych uprawnien)"
    )
    concurrency = data.get("concurrency")
    assert concurrency, "Workflow nie ma sekcji concurrency"
    assert concurrency["group"] == "${{ github.workflow }}-${{ github.ref }}"
    assert concurrency["cancel-in-progress"] is True


def test_ci_workflow_actions_pinned_to_sha() -> None:
    """Actions musza byc przypiete do pelnych SHA-1 (ochrona przed
    przejeciem tagu), z komentarzem wersji dla czytelnosci."""
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    steps = data["jobs"]["test"]["steps"]
    uses = [str(step.get("uses", "")) for step in steps if step.get("uses")]
    assert uses, "Workflow nie uzywa zadnych actions"

    for ref in uses:
        action, _, version = ref.partition("@")
        assert action.startswith("actions/"), f"Nieznana action: {ref}"
        assert re.fullmatch(r"[0-9a-f]{40}", version), (
            f"Action {action} nie jest przypiete do SHA-1: {ref}"
        )


def test_ci_workflow_artifact_retention_and_matrix() -> None:
    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    steps = data["jobs"]["test"]["steps"]
    upload = next(s for s in steps if "upload-artifact" in str(s.get("uses", "")))
    assert upload["with"].get("retention-days") == 14, (
        "Artefakt matrix-page musi miec retention-days: 14"
    )

    matrix = data["jobs"]["test"]["strategy"]["matrix"]["python-version"]
    assert "3.12" in matrix and "3.13" in matrix, (
        f"Matrix Python ma pokrywac 3.12 i 3.13, jest: {matrix}"
    )
    assert data["jobs"]["test"]["strategy"]["fail-fast"] is False

    setup = next(s for s in steps if "setup-python" in str(s.get("uses", "")))
    # Self-hosted runner: cache pip w Actions Cache to upload ~3.6 GB stacku
    # torch/CUDA w post-stepie (8+ min). Site-packages zostaja lokalnie.
    assert "cache" not in setup["with"], (
        "setup-python na self-hosted runnerze nie moze wlaczac cache pip"
    )
    assert "self-hosted" in data["jobs"]["test"]["runs-on"]
    assert data["env"].get("PYTHONNOUSERSITE") == "1"


def test_ci_workflow_python_matches_pyproject_requirement() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*">=\d+\.(\d+)"', pyproject_text)
    assert match is not None, "Brak wymogu requires-python w pyproject.toml"
    min_minor = int(match.group(1))

    data = yaml.safe_load(CI_FILE.read_text(encoding="utf-8"))
    test_job = data["jobs"]["test"]
    matrix = test_job["strategy"]["matrix"]["python-version"]
    assert matrix, "Job CI nie definiuje matrix python-version"

    for version in matrix:
        minor = int(str(version).split(".")[-1])
        assert minor >= min_minor, (
            f"CI uzywa Pythona 3.{minor}, ale pyproject wymaga >=3.{min_minor}"
        )


def test_matrix_page_exists_and_has_table() -> None:
    assert MATRIX_PAGE.is_file(), "Plik docs/matrix.html nie istnieje"
    text = MATRIX_PAGE.read_text(encoding="utf-8")
    assert "<table" in text, "Wygenerowana strona nie zawiera tabeli"
    assert "<!DOCTYPE html>" in text


def test_matrix_page_has_no_em_dash() -> None:
    text = MATRIX_PAGE.read_text(encoding="utf-8")
    assert "\u2014" not in text, "Strona macierzy zawiera niedozwolony znak em-dash"

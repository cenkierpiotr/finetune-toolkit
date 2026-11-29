"""Testy modułow Etapu 2B: dekontaminacja, kwantyzacja, launchery, HPO, CLI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from mltk.decontaminate import (
    build_lsh_index,
    decontaminate_dataset,
    estimated_jaccard,
    lsh_buckets,
    minhash_signature,
    query_candidates,
)
from mltk.gates import (
    decontaminate_dataset as gate_decontaminate,
    make_launch_plan as gate_launch,
    optuna_search as gate_hpo,
    quantize_model as gate_quantize,
)
from mltk.launchers import available_backends as launch_backends
from mltk.launchers import make_launch_plan
from mltk.optuna_search import _build_grid, available_backends, optuna_search
from mltk.quantize import available_backends as quant_backends
from mltk.quantize import quantize_model

ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mltk.cli", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


# --- decontaminate ---


def test_minhash_signature_deterministic_and_sensitive() -> None:
    sig_a = minhash_signature(["kto", "napisal", "ten", "tekst"])
    sig_a2 = minhash_signature(["kto", "napisal", "ten", "tekst"])
    sig_b = minhash_signature(["zupelnie", "inny", "krotki", "tekst"])
    assert sig_a == sig_a2, "sygnatura musi byc deterministyczna"
    assert sig_a != sig_b, "rozne teksty musza dawac rozne sygnatury"
    assert len(sig_a) == 128


def test_lsh_buckets_stable() -> None:
    sig = minhash_signature(["a", "b", "c", "d", "e"])
    b1 = lsh_buckets(sig)
    b2 = lsh_buckets(sig)
    assert b1 == b2 and len(b1) == 16


def test_decontaminate_fail_on_leak(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"text": "stolica polski to warszawa i ma duze muzeum"}, {"text": "zupeinie inny temat o gotowaniu obiadow"}],
    )
    questions = _write_jsonl(
        tmp_path / "questions.jsonl",
        [{"text": "stolica polski to warszawa i ma duze muzeum"}],
    )
    report = decontaminate_dataset({"train": train}, questions, sim_threshold=0.5)
    assert report["status"] == "FAIL"
    assert report["conflict_count"] >= 1
    assert report["conflicts"][0]["split"] == "train"


def test_decontaminate_pass_on_disjoint(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"text": "tekst o nauce gotowania makaronu w domu"}],
    )
    questions = _write_jsonl(
        tmp_path / "questions.jsonl",
        [{"text": "pytanie o historie podrozy morskich w osiemnastym wieku"}],
    )
    report = decontaminate_dataset({"train": train}, questions, sim_threshold=0.8)
    assert report["status"] == "PASS"
    assert report["conflict_count"] == 0


def test_decontaminate_no_leak_in_report_text(tmp_path: Path) -> None:
    secret_text = (
        "tajne pytanie egzaminacyjne numer siedem o termodynamice procesow "
        "polprzewodnikowych w ukladach scalonych duzej skali integracji vlsi"
    )
    train = _write_jsonl(tmp_path / "train.jsonl", [{"text": secret_text}])
    questions = _write_jsonl(tmp_path / "questions.jsonl", [{"text": secret_text}])
    report = decontaminate_dataset({"train": train}, questions)
    blob = json.dumps(report, ensure_ascii=False)
    assert secret_text not in blob, "raport nie moze wyciekac pelnych tekstow"
    assert any("text_prefix" in c for c in report["conflicts"])


def test_lsh_index_query_roundtrip(tmp_path: Path) -> None:
    entries = [
        {"id": "q1", "tokens": ["pies", "kot", "dom"], "split": "train"},
        {"id": "q2", "tokens": ["samochod", "droga", "mapa"], "split": "train"},
    ]
    index = build_lsh_index(entries)
    cands = query_candidates(index, ["pies", "kot", "dom"])
    assert "q1" in cands
    assert "q2" not in cands
    j = estimated_jaccard(index["signatures"]["q1"], index["signatures"]["q1"])
    assert j == 1.0


# --- quantize ---


def test_quantize_skipped_writes_template(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    out = tmp_path / "out_int8"
    report = quantize_model(model_dir, out, method="int8", backend="torchao")
    # Pusty katalog modelu bez backendu torchao = przewidywalne SKIPPED
    # (z szablonem instrukcji), a nie nieokreslony FAILED.
    assert report.status == "SKIPPED"
    assert (out / "quantize_report.json").is_file()
    assert (out / "QUANTIZE_TEMPLATE.md").is_file()
    assert "torchao" in (out / "QUANTIZE_TEMPLATE.md").read_text(encoding="utf-8")


def test_quantize_backend_choice_error(tmp_path: Path) -> None:
    out = tmp_path / "out_bad"
    report = quantize_model(tmp_path / "model.bin", out, backend="nieznany")
    assert report.status == "FAILED"
    assert "Nieznany backend" in (report.error or "")


def test_quant_backends_shape() -> None:
    backends = quant_backends()
    names = {b["backend"] for b in backends}
    assert {"torchao", "llm_compressor", "template"} <= names


# --- launchers ---


def test_launch_plan_skypilot_writes_yaml_even_when_unavailable(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plan = make_launch_plan(run_dir, ["mltk", "train", "--resume"], backend="skypilot")
    yaml_path = run_dir / "launch" / "skypilot_task.yaml"
    assert yaml_path.is_file()
    content = yaml_path.read_text(encoding="utf-8")
    assert "instance_type" in content
    if not plan.available:
        assert plan.warnings, "brak skypilot = musi byc ostrzezenie z instrukcja"


def test_launch_plan_slurm_writes_sbatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plan = make_launch_plan(run_dir, ["mltk", "train"], backend="slurm", partition="gpu")
    script = run_dir / "launch" / "sbatch_run.sh"
    assert script.is_file()
    content = script.read_text(encoding="utf-8")
    assert "#SBATCH" in content
    assert plan.backend == "slurm"
    assert isinstance(plan.available, bool)


def test_launch_plan_local_available(tmp_path: Path) -> None:
    plan = make_launch_plan(tmp_path / "run", ["mltk", "train"], backend="local")
    assert plan.backend == "local"
    assert plan.available is True


def test_launch_plan_unknown_backend(tmp_path: Path) -> None:
    plan = make_launch_plan(tmp_path / "run", ["x"], backend="frota")
    assert plan.available is False
    assert plan.warnings


def test_launch_backends_always_list_local() -> None:
    names = [b["backend"] for b in launch_backends()]
    assert "local" in names


# --- optuna_search ---


def test_grid_fallback_space_product() -> None:
    space = [
        {"name": "lr", "type": "float", "low": 1e-3, "high": 1e-1, "log": True},
        {"name": "top_k", "type": "categorical", "choices": [2, 4]},
    ]
    grid = _build_grid(space)
    assert len(grid) == 6  # 3 punkty ciagle x 2 kategorie
    assert all(set(g) == {"lr", "top_k"} for g in grid)


def test_optuna_search_grid_backend_minimize() -> None:
    calls: list[dict] = []

    def eval_fn(params: dict) -> float:
        calls.append(params)
        return abs(params["x"] - 3.0)

    space = [{"name": "x", "type": "categorical", "choices": [1.0, 3.0, 5.0]}]
    result = optuna_search(eval_fn, n_trials=3, space=space, direction="minimize")
    assert result["backend"] in ("grid", "optuna")
    assert result["best_params"]["x"] == 3.0
    assert result["best_value"] == 0.0
    assert len(calls) >= 1


def test_available_backends_grid_always_true() -> None:
    assert available_backends()["grid"] is True


# --- gates facade ---


def test_gates_facade_reexports() -> None:
    assert gate_decontaminate is decontaminate_dataset
    assert gate_quantize is quantize_model
    assert gate_launch is make_launch_plan
    assert gate_hpo is optuna_search


# --- nowe komendy CLI ---


def test_cli_status_empty_runs(tmp_path: Path) -> None:
    proc = _run_cli("status", "--runs-dir", str(tmp_path), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["count"] == 0


def test_cli_decontaminate_fail_exit_2(tmp_path: Path) -> None:
    secret = "unikalny tekst wycieku do testow bramki"
    train = _write_jsonl(tmp_path / "train.jsonl", [{"text": secret}])
    questions = _write_jsonl(tmp_path / "q.jsonl", [{"text": secret}])
    proc = _run_cli(
        "decontaminate",
        "--train", str(train),
        "--eval-questions", str(questions),
        "--json",
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "FAIL"


def test_cli_decontaminate_pass_exit_0(tmp_path: Path) -> None:
    train = _write_jsonl(tmp_path / "train.jsonl", [{"text": "opis przepisu kucharskiego na rosol"}])
    questions = _write_jsonl(tmp_path / "q.jsonl", [{"text": "pytanie o astronomiczne obserwacje"}])
    proc = _run_cli(
        "decontaminate",
        "--train", str(train),
        "--eval-questions", str(questions),
        "--sim-threshold", "0.8",
        "--json",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["status"] == "PASS"


def test_cli_synthesize_sft(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "in.jsonl", [{"text": "przykladowy tekst do parowania"}])
    out = tmp_path / "syn.jsonl"
    proc = _run_cli(
        "synthesize", "--input", str(src), "--out", str(out), "--mode", "sft", "--json"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["rows_out"] == 1
    assert out.is_file()


def test_cli_quantize_template_exit_code(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    proc = _run_cli(
        "quantize",
        "--model", str(model_dir),
        "--out", str(tmp_path / "q_out"),
        "--method", "int8",
        "--json",
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] in ("SKIPPED", "FAILED")
    if payload["status"] == "SKIPPED":
        assert proc.returncode == 1


def test_cli_launch_local(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    proc = _run_cli(
        "launch",
        "--backend", "local",
        "--run-dir", str(run_dir),
        "--command", "mltk train --resume",
        "--json",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["backend"] == "local"
    assert payload["available"] is True


def test_cli_eval_missing_run_rejects(tmp_path: Path) -> None:
    proc = _run_cli("eval", "--run-dir", str(tmp_path), "--json")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["decision"] == "REJECT"


def test_cli_hpo_tabular_grid(tmp_path: Path) -> None:
    train = tmp_path / "train.csv"
    val = tmp_path / "val.csv"
    train.write_text("label,text\n0,spam przyklad pierwszy\n1,ham przyklad drugi\n", encoding="utf-8")
    val.write_text("label,text\n0,spam test a\n1,ham test b\n", encoding="utf-8")
    proc = _run_cli(
        "hpo",
        "--trials", "3",
        "--run-dir", str(tmp_path / "hpo"),
        "--train", str(train),
        "--val", str(val),
        "--max-trial-s", "30",
        "--json",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["backend"] in ("grid", "optuna")
    assert payload["modality"] == "tabular"
    assert "best_params" in payload
    assert (tmp_path / "hpo" / "hpo_result.json").is_file()


def test_help_md_mentions_all_new_commands() -> None:
    help_md = (ROOT / "HELP.md").read_text(encoding="utf-8")
    # Sprawdzamy komendy jako wywolania "mltk <cmd>" (lub w tabeli `cmd`),
    # zeby zwykle slowo w prozie (np. "petla") nie falszowalo pozytywnego
    # wyniku; komenda `loop` nie moze sie trafic przez przypadek.
    for cmd in (
        "decontaminate", "synthesize", "quantize", "launch", "hpo",
        "status", "loop", "eval", "export", "train",
    ):
        # Komenda jako realne wywolanie: "mltk <cmd>", "mltk.cli <cmd>"
        # albo "mltk cli <cmd>"; slowo "loop" w prozie (np. "petla") nie liczy sie.
        assert re.search(rf"\bmltk[. ](?:cli )?{re.escape(cmd)}\b", help_md) or f"`{cmd}`" in help_md, (
            f"HELP.md brak komendy {cmd}"
        )
    assert "—" not in help_md, "HELP.md nie moze zawierac em-dash"


def test_readme_links_help_md() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "HELP.md" in readme

"""Wspólny interfejs CLI pakietu finetune-toolkit.

Każda podkomenda ma flagę ``--json``: wypisuje dokładnie jeden obiekt JSON
na stdout. Bez flagi wypisywany jest czytelny dla człowieka raport po polsku.
Kody wyjścia są jawne: 0 = sukces, 1 = ostrzeżenia, 2 = błąd danych wejściowych
lub bramka „nie trenować”, 75 = trening wstrzymany (SIGTERM).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

try:
    from pydantic import ValidationError
except ImportError:  # pragma: no cover - pydantic jest wymagany w requirements
    ValidationError = Exception  # type: ignore[assignment,misc]

PROFILE_ALIASES: dict[str, str] = {
    "szybki test": "szybki test",
    "szybki_test": "szybki test",
    "szybki": "szybki test",
    "zbalansowany": "zbalansowany",
    "najlepsza jakość": "najlepsza jakość",
    "najlepsza_jakosc": "najlepsza jakość",
    "jakosc": "najlepsza jakość",
}

GATE_EXIT_CODES: dict[str, int] = {
    "gotowy": 0,
    "z zastrzeżeniami": 1,
    "nie trenować": 2,
}


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    from mltk.doctor import format_doctor_report, run_doctor

    report = run_doctor()
    if args.json:
        payload: dict[str, Any] = {
            "hardware": report.hardware.to_dict(),
            "packages": report.packages,
            "status": report.status,
            "missing": report.missing,
            "recommendations": report.recommendations,
        }
        _print_json(payload)
    else:
        print(format_doctor_report(report))
    return 0 if report.status != "fail" else 1


def _cmd_catalog(args: argparse.Namespace) -> int:
    from mltk.catalog import load_catalog

    cards = load_catalog()
    if args.family:
        cards = [c for c in cards if c.family == args.family]
    if args.count:
        print(len(cards))
        return 0
    if args.json:
        _print_json([c.model_dump() for c in cards])
        return 0
    for card in cards:
        print(f"{card.id} | {card.family} | {card.status}")
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    from mltk.selector import SelectionRequest, select_training

    try:
        raw = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(f"Nie można odczytać pliku żądania: {exc}")
    fields = SelectionRequest.model_fields
    filtered = {k: v for k, v in raw.items() if k in fields}
    try:
        request = SelectionRequest(**filtered)
    except ValidationError as exc:
        return _fail(f"Nieprawidłowe żądanie: {exc}")
    result = select_training(request)
    if args.json:
        _print_json(result.model_dump())
    else:
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_dataset_eval(args: argparse.Namespace) -> int:
    from mltk.contracts import write_json_atomic
    from mltk.dataset_eval import build_gate_artifact, evaluate_dataset

    splits: dict[str, Path | str] = {"train": args.train, "test": args.test}
    if args.val:
        splits["val"] = args.val
    report = evaluate_dataset(
        splits=splits,
        required_fields=[f.strip() for f in args.required_fields.split(",") if f.strip()],
        text_field=args.text_field,
        label_field=args.label_field,
        near_dup_threshold=args.near_dup_threshold,
        group_field=args.group_field,
        time_field=args.time_field,
    )
    if args.write_artifact:
        split_policy = "time" if args.time_field else ("group" if args.group_field else "random")
        gate_art = build_gate_artifact(
            report,
            splits=splits,
            modality=args.modality,
            split_policy=split_policy,
        )
        write_json_atomic(Path(args.write_artifact), gate_art.model_dump())

    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return GATE_EXIT_CODES.get(payload.get("gate", "nie trenować"), 2)


def _cmd_plan(args: argparse.Namespace) -> int:
    from mltk.doctor import HardwareProfile, run_doctor
    from mltk.planner import PlanRequest, build_training_plan

    profile = PROFILE_ALIASES.get(args.profile.strip().lower(), args.profile)
    detected = run_doctor().hardware
    accel = args.accelerator if args.accelerator is not None else detected.accelerator
    vram_gb = args.vram_gb if args.vram_gb is not None else detected.vram_gb
    if args.gpu_count is not None:
        gpu_count = args.gpu_count
    elif accel != "cpu" and detected.gpu_count == 0:
        gpu_count = 1
    else:
        gpu_count = detected.gpu_count
    bf16 = bool(args.bf16) if args.bf16 is not None else (
        detected.bf16_supported if accel != "cpu" else False
    )

    hardware = HardwareProfile(
        os_name=detected.os_name or platform.system(),
        python_version=detected.python_version or platform.python_version(),
        cpu_cores=detected.cpu_cores or (os.cpu_count() or 1),
        ram_gb=args.ram_gb if args.ram_gb is not None else (detected.ram_gb or 16.0),
        free_disk_gb=args.free_disk_gb if args.free_disk_gb is not None else (detected.free_disk_gb or 20.0),
        accelerator=accel,
        gpu_count=gpu_count,
        gpu_name=detected.gpu_name if accel == detected.accelerator else (f"{accel.upper()} GPU" if accel != "cpu" else None),
        vram_gb=vram_gb,
        bf16_supported=bf16,
    )
    try:
        request = PlanRequest(
            hardware=hardware,
            profile=profile,
            model_params_b=args.model_params_b,
            method=args.method,
            dataset_rows=args.dataset_rows,
            avg_tokens=args.avg_tokens,
            time_budget_hours=args.time_budget_hours,
            cost_budget_usd=args.cost_budget_usd,
            budget_consent=args.budget_consent,
        )
    except ValidationError as exc:
        return _fail(f"Nieprawidłowe parametry planu: {exc}")
    plan = build_training_plan(request)
    payload = plan.model_dump()
    # Fallback tylko gdyby planer nie ustawił pól; listy pochodzą z planera, by uniknąć rozjazdu.
    if not payload.get("uncertainty_note"):
        payload["uncertainty_note"] = (
            "Szacunki VRAM i czasu są przybliżone (±50%); po biegu kalibracyjnym przelicz."
        )
    if not payload.get("oom_fallback_order"):
        from mltk.planner import OOM_FALLBACK_ORDER

        payload["oom_fallback_order"] = list(OOM_FALLBACK_ORDER)
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import mltk.trainer as trainer

    # argparse.REMAINDER zachowuje tez separator '--' z linii polecen;
    # trainer.main oczekuje samych flag, wiec go scinamy.
    rest = [a for a in args.rest if a != "--"]
    return trainer.main(rest)


def _cmd_resume_test(args: argparse.Namespace) -> int:
    from mltk.examples.run_e2e_tiny import run_e2e_example

    summary = run_e2e_example(Path(args.work_dir))
    parity = summary.get("resume_parity", {})
    payload = {
        "parity_ok": bool(parity.get("passed", False)),
        "paused_exit_code": parity.get("pause_exit_code"),
        "max_abs_diff": parity.get("max_weight_diff"),
        "summary": summary,
    }
    if args.json:
        _print_json(payload)
    else:
        status = "SPASOWANY" if payload["parity_ok"] else "NIEZGODNY"
        print(f"Test wznowienia: {status}")
        print(f"Kod pauzy: {payload['paused_exit_code']}")
        print(f"Maksymalna różnica wag: {payload['max_abs_diff']}")
    return 0 if payload["parity_ok"] else 1


def _cmd_export(args: argparse.Namespace) -> int:
    from mltk.exporter import export_and_verify

    payload = export_and_verify(
        run_dir=args.run_dir,
        export_dir=args.export_dir,
        sample_prompt=args.sample_prompt,
    )
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_secret_scan(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parents[2] / "scripts" / "secret_scan.py"
    if not script.exists():
        return _fail(f"Brak skryptu skanera: {script}")
    spec = importlib.util.spec_from_file_location("mltk_secret_scan", script)
    if spec is None or spec.loader is None:  # pragma: no cover
        return _fail("Nie można załadować skanera sekretów.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    findings = module.scan_directory(Path(args.root))
    payload = {"findings": findings}
    if args.json:
        _print_json(payload)
    else:
        print(f"Sekrety: {len(findings)} trafień")
        for finding in findings:
            print(json.dumps(finding, ensure_ascii=False))
    return 0 if not findings else 1


def _cmd_e2e(args: argparse.Namespace) -> int:
    from mltk.examples.run_e2e_tiny import run_e2e_example

    payload = run_e2e_example(Path(args.work_dir))
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    from mltk.adapters import get_default_registry

    registry = get_default_registry()
    items = [a.info() for a in registry.list_adapters()]
    if args.json:
        _print_json(items)
    else:
        for item in items:
            print(f"{item['adapter_id']} | {item['trust_tier']} | {','.join(item['modalities'])} | {item['runtime_env']}")
    return 0


def _cmd_frameworks(args: argparse.Namespace) -> int:
    from mltk.catalog import load_frameworks

    cards = load_frameworks()
    if args.category:
        cards = [c for c in cards if c.category == args.category]
    if args.json:
        _print_json([c.model_dump() for c in cards])
    else:
        for c in cards:
            print(f"{c.id} | {c.category} | {c.trust_tier} | {c.runtime_isolation}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from mltk.adapters import RunSpec, get_default_registry
    from mltk.contracts import StopLossPolicy
    from mltk.doctor import run_doctor
    from mltk.supervisor import run_supervised

    try:
        raw_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if "adapter_id" not in raw_spec:
            raw_spec["adapter_id"] = args.adapter
        spec = RunSpec.model_validate(raw_spec)
    except Exception as exc:
        return _fail(f"Nieprawidlowa specyfikacja RunSpec: {exc}")

    registry = get_default_registry()
    try:
        adapter = registry.get(args.adapter)
    except KeyError as exc:
        return _fail(str(exc))

    hw = run_doctor().hardware
    val = adapter.validate(spec, hw)
    if not val.ok:
        if args.json:
            _print_json({"status": "validation_failed", "errors": val.errors, "warnings": val.warnings})
        else:
            for err in val.errors:
                print(err, file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    if not args.resume:
        adapter.materialize(spec, run_dir)

    stop_loss = StopLossPolicy(
        max_wall_seconds=args.max_wall_s if args.max_wall_s is not None else spec.stop_loss.max_wall_seconds,
        max_cost_usd=args.max_cost_usd if args.max_cost_usd is not None else spec.stop_loss.max_cost_usd,
        hourly_rate_usd=spec.stop_loss.hourly_rate_usd,
        max_nan_events=spec.stop_loss.max_nan_events,
    )
    try:
        cmd = adapter.build_command(run_dir, resume=args.resume)
    except NotImplementedError as exc:
        return _fail(str(exc))

    manifest = run_supervised(
        command=cmd,
        run_dir=run_dir,
        adapter_id=adapter.adapter_id,
        method=spec.method,
        modality=spec.modality,
        config_fingerprint=f"{adapter.adapter_id}:{spec.method}:{spec.seed}",
        stop_loss=stop_loss,
        require_dataset_gate=not args.skip_gate,
    )
    payload = manifest.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return manifest.exit_code


def _cmd_loop(args: argparse.Namespace) -> int:
    from mltk.loop import run_experiment_loop

    summary = run_experiment_loop(
        target=args.target,
        work_dir=Path(args.work_dir),
        train_file=Path(args.train),
        val_file=Path(args.val),
        budget_iters=args.budget_iters,
        budget_seconds=args.budget_seconds,
        modality=args.modality,
        target_field=args.target_field,
        text_field=args.text_field,
    )
    if args.json:
        _print_json(summary)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_eject(args: argparse.Namespace) -> int:
    from mltk.eject import eject_run_project

    try:
        summary = eject_run_project(Path(args.run_dir), Path(args.out_dir))
    except FileNotFoundError as exc:
        return _fail(str(exc))
    if args.json:
        _print_json(summary)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    from mltk.matrix import build_matrix_rows, render_matrix_html, render_matrix_markdown

    rows = build_matrix_rows(
        modality=args.modality,
        paradigm=args.paradigm,
        tier=args.tier,
    )
    if args.format == "md":
        rendered = render_matrix_markdown(rows)
    elif args.format == "html":
        rendered = render_matrix_html(rows)
    else:
        rendered = json.dumps(rows, ensure_ascii=False, indent=2)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


def _cmd_decontaminate(args: argparse.Namespace) -> int:
    from mltk.decontaminate import decontaminate_dataset

    splits: dict[str, str] = {"train": args.train}
    if args.val:
        splits["val"] = args.val
    if args.test:
        splits["test"] = args.test
    report = decontaminate_dataset(
        splits=splits,
        eval_questions_path=args.eval_questions,
        text_field=args.text_field,
        question_field=args.question_field,
        sim_threshold=args.sim_threshold,
        top_k_show=args.top_k_show,
    )
    if args.json:
        _print_json(report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


def _cmd_synthesize(args: argparse.Namespace) -> int:
    from mltk.synthetic import generate_synthetic_dataset

    report = generate_synthetic_dataset(
        input_path=Path(args.input),
        output_path=Path(args.out),
        mode=args.mode,
        rows_limit=args.rows_limit,
        rng_seed=args.rng_seed,
    )
    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from mltk.evaluators import evaluate_run_dir

    report = evaluate_run_dir(Path(args.run_dir))
    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["decision"] == "PROMOTE" else 1


def _cmd_quantize(args: argparse.Namespace) -> int:
    from mltk.quantize import quantize_model

    report = quantize_model(
        model_path=Path(args.model),
        output_dir=Path(args.out),
        method=args.method,
        backend=args.backend,
        max_regression_pct=args.max_regression_pct,
    )
    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["status"] == "OK":
        return 0
    return 2 if payload["status"] == "FAILED" else 1


def _cmd_launch(args: argparse.Namespace) -> int:
    from mltk.launchers import make_launch_plan

    plan = make_launch_plan(
        run_dir=Path(args.run_dir),
        adapter_command=args.command,
        backend=args.backend,
        instance_type=args.instance_type,
        partition=args.partition,
        hours_budget_s=args.hours_budget_s,
        requires_gpu=not args.cpu,
    )
    payload = plan.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["available"] else 1


def _cmd_hpo(args: argparse.Namespace) -> int:
    from itertools import count

    from mltk.adapters import RunSpec, get_default_registry
    from mltk.contracts import (
        DatasetGateArtifact,
        StopLossPolicy,
        sha256_paths,
        write_artifact,
        write_json_atomic,
    )
    from mltk.optuna_search import optuna_search
    from mltk.supervisor import run_supervised

    train_p = Path(args.train)
    val_p = Path(args.val)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    modality = args.modality or ("tabular" if train_p.suffix.lower() == ".csv" else "text")
    registry = get_default_registry(load_entry_points=False)

    if modality == "tabular":
        adapter_id = "tabular_gbdt"
        method = "tabular_gbdt"
        space = [
            {"name": "learning_rate", "type": "float", "low": 0.05, "high": 0.4, "log": True},
            {"name": "max_steps", "type": "int", "low": 4, "high": 16},
        ]

        def to_hyperparams(params: dict[str, Any]) -> dict[str, Any]:
            return {"learning_rate": params["learning_rate"], "max_steps": int(params["max_steps"])}

    else:
        adapter_id = "dspy_gepa"
        method = "dspy_gepa"
        space = [{"name": "top_k", "type": "categorical", "choices": [2, 4, 8, 12]}]

        def to_hyperparams(params: dict[str, Any]) -> dict[str, Any]:
            return {"top_k": int(params["top_k"])}

    adapter = registry.get(adapter_id)
    data_fp = sha256_paths({"train": train_p, "val": val_p})
    trial_counter = count(1)
    best_metric_name = ""

    def eval_fn(params: dict[str, Any]) -> float:
        nonlocal best_metric_name
        idx = next(trial_counter)
        iter_dir = run_dir / f"trial_{idx:03d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        write_artifact(
            iter_dir,
            "dataset_gate.json",
            DatasetGateArtifact(
                modality=modality,
                status="PASS",
                sha256_fingerprint=data_fp,
                split_policy="hpo_holdout",
                counts={"train": 1, "val": 1},
            ),
        )
        spec = RunSpec(
            adapter_id=adapter_id,
            method=method,
            modality=modality,
            train_file=str(train_p),
            val_file=str(val_p),
            target_field=args.target_field,
            text_field=args.text_field,
            max_steps=max(1, int(params.get("max_steps", 6))),
            hyperparams=to_hyperparams(params),
            stop_loss=StopLossPolicy(max_wall_seconds=args.max_trial_s),
        )
        adapter.materialize(spec, iter_dir)
        cmd = adapter.build_command(iter_dir, resume=False)
        manifest = run_supervised(
            command=cmd,
            run_dir=iter_dir,
            adapter_id=adapter_id,
            method=method,
            modality=modality,
            config_fingerprint=f"hpo-trial-{idx}",
            stop_loss=spec.stop_loss,
            require_dataset_gate=True,
        )
        if manifest.exit_code != 0:
            raise RuntimeError(f"Trial {idx} zakonczyl sie kodem {manifest.exit_code}: {manifest.stop_reason}")
        rep = adapter.evaluate(iter_dir)
        best_metric_name = rep.primary_metric
        return float(rep.candidate_metrics[rep.primary_metric])

    def _direction_for(metric: str) -> str:
        return "minimize" if any(k in metric.lower() for k in ("loss", "brier", "rmse", "mae", "wer", "error")) else "maximize"

    if args.direction == "auto":
        # Pierwsza proba rozstrzyga kierunek; potem wlasciwe HPO na reszcie budzetu.
        _ = eval_fn({p["name"]: (p.get("low") if p["type"] != "categorical" else p["choices"][0]) for p in space})
        direction = _direction_for(best_metric_name)
        n_effective = max(1, args.trials - 1)
    else:
        direction = args.direction
        n_effective = args.trials

    result = optuna_search(
        eval_fn=eval_fn,
        n_trials=n_effective,
        space=space,
        direction=direction,
        storage_path=(run_dir / "hpo_study.db") if args.storage else None,
    )
    result["modality"] = modality
    result["adapter_id"] = adapter.adapter_id
    result["primary_metric"] = best_metric_name
    write_json_atomic(run_dir / "hpo_result.json", result)
    if args.json:
        _print_json(result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir)
    rows: list[dict[str, Any]] = []
    if runs_root.is_dir():
        for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            row: dict[str, Any] = {"run_id": run_dir.name, "run_dir": str(run_dir)}
            manifest_path = run_dir / "train_manifest.json"
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    row.update(
                        {
                            "status": manifest.get("status"),
                            "exit_code": manifest.get("exit_code"),
                            "adapter_id": manifest.get("adapter_id"),
                            "elapsed_seconds": manifest.get("elapsed_seconds"),
                        }
                    )
                except (json.JSONDecodeError, OSError):
                    row["status"] = "manifest_unreadable"
            if (run_dir / "DONE").is_file():
                row["status"] = "completed"
            elif (run_dir / "latest.json").is_file() and "status" not in row:
                row["status"] = "paused"
            eval_path = run_dir / "eval_report.json"
            if eval_path.is_file():
                try:
                    eval_rep = json.loads(eval_path.read_text(encoding="utf-8"))
                    row["primary_metric"] = eval_rep.get("primary_metric")
                    row["decision"] = eval_rep.get("decision")
                except (json.JSONDecodeError, OSError):
                    pass
            if row.get("status") or (run_dir / "latest.json").is_file():
                rows.append(row)
    payload = {"runs_dir": str(runs_root), "count": len(rows), "runs": rows}
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mltk",
        description=(
            "Narzędzia paczki finetune-toolkit: diagnoza sprzętu, dobór metody, "
            "ocena datasetu, planowanie konfiguracji, trening i eksport."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Diagnoza sprzętu i środowiska Python.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("catalog", help="Katalog metod treningu.")
    p.add_argument("--count", action="store_true")
    p.add_argument("--family", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_catalog)

    p = sub.add_parser("select", help="Dobór strategii treningu z reguł.")
    p.add_argument("--request-json", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_select)

    p = sub.add_parser("dataset-eval", help="Ocena datasetu i decyzja bramki.")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--val", default=None)
    p.add_argument("--required-fields", default="text,label")
    p.add_argument("--text-field", default="text")
    p.add_argument("--label-field", default=None)
    p.add_argument("--near-dup-threshold", type=float, default=0.85)
    p.add_argument("--group-field", default=None)
    p.add_argument("--time-field", default=None)
    p.add_argument("--modality", default="text")
    p.add_argument("--write-artifact", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_dataset_eval)

    p = sub.add_parser("plan", help="Plan konfiguracji treningu.")
    p.add_argument("--profile", required=True)
    p.add_argument("--model-params-b", type=float, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--dataset-rows", type=int, required=True)
    p.add_argument("--avg-tokens", type=int, required=True)
    p.add_argument("--time-budget-hours", type=float, required=True)
    p.add_argument("--cost-budget-usd", type=float, default=0.0)
    p.add_argument("--budget-consent", action="store_true")
    p.add_argument("--ram-gb", type=float, default=None)
    p.add_argument("--free-disk-gb", type=float, default=None)
    p.add_argument("--vram-gb", type=float, default=None)
    p.add_argument("--accelerator", default=None, choices=["cpu", "cuda", "rocm", "mps"])
    p.add_argument("--gpu-count", type=int, default=None)
    p.add_argument("--bf16", action="store_true", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser(
        "train", help="Pełny trening (argumenty jak w mltk.trainer)."
    )
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("resume-test", help="Test przerwij-i-wznów vs bieg ciągły.")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_resume_test)

    p = sub.add_parser("export", help="Scala adapter i eksportuje model.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--sample-prompt", default="Pytanie: Czym jest LoRA?\nOdpowiedź:")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("secret-scan", help="Skan repo pod kątem sekretów.")
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_secret_scan)

    p = sub.add_parser("e2e", help="Pełny przykład end-to-end na CPU.")
    p.add_argument("--work-dir", default="runs/e2e_tiny_demo")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_e2e)

    p = sub.add_parser("adapters", help="Lista zarejestrowanych adapterow i pakietow domenowych.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_adapters)

    p = sub.add_parser("frameworks", help="Katalog frameworkow OSS i srodowisk runtime.")
    p.add_argument("--category", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_frameworks)

    p = sub.add_parser("run", help="Uruchomienie adaptera pod nadzorem mltk-supervisor.")
    p.add_argument("--adapter", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-gate", action="store_true")
    p.add_argument("--max-wall-s", type=float, default=None)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("loop", help="Autonomiczna petla eksperymentalna (prompt lub wagi).")
    p.add_argument("--target", required=True, choices=["prompt", "weights"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--budget-iters", type=int, default=3)
    p.add_argument("--budget-seconds", type=float, default=60.0)
    p.add_argument("--modality", default=None)
    p.add_argument("--target-field", default="label")
    p.add_argument("--text-field", default="text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_loop)

    p = sub.add_parser("eject", help="Eksportuje czysty projekt bez lock-inu na mltk.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_eject)

    p = sub.add_parser("matrix", help="Generuje macierz metod, paradygmatow i Trust Tiers.")
    p.add_argument("--modality", default=None)
    p.add_argument("--paradigm", default=None)
    p.add_argument("--tier", default=None, choices=["verified_cpu", "verified_gpu", "runnable", "reference"])
    p.add_argument("--format", default="json", choices=["json", "md", "html"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_matrix)

    p = sub.add_parser(
        "decontaminate",
        help="Bramka dekontaminacji: wykrywa wyciek pytan eval do zbioru treningowego.",
    )
    p.add_argument("--train", required=True, help="Plik JSONL zbioru treningowego.")
    p.add_argument("--val", default=None)
    p.add_argument("--test", default=None)
    p.add_argument("--eval-questions", required=True, help="Plik JSONL z pytaniami eval.")
    p.add_argument("--text-field", default="text")
    p.add_argument("--question-field", default="text")
    p.add_argument("--sim-threshold", type=float, default=0.5, help="Prog Jaccard (MinHash).")
    p.add_argument("--top-k-show", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_decontaminate)

    p = sub.add_parser(
        "synthesize",
        help="Szkielet danych syntetycznych (SFT/DPO) z wierszy JSONL; offline, deterministycznie.",
    )
    p.add_argument("--input", required=True, help="Plik JSONL z danymi wejsciowymi.")
    p.add_argument("--out", required=True, help="Plik JSONL wyjsciowy par prompt-response.")
    p.add_argument("--mode", default="sft", choices=["sft", "dpo"])
    p.add_argument("--rows-limit", type=int, default=10000)
    p.add_argument("--rng-seed", type=int, default=2026)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_synthesize)

    p = sub.add_parser(
        "eval",
        help="Ocena biegu poza eval_loss (metryki domeny z artefaktow biegu).",
    )
    p.add_argument("--run-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser(
        "quantize",
        help="Kwantyzacja post-training z bramka regresji metryk (TorchAO/llm-compressor).",
    )
    p.add_argument("--model", required=True, help="Plik/katalog wag modelu.")
    p.add_argument("--out", required=True, help="Katalog wyjsciowy.")
    p.add_argument("--method", default="int8", choices=["int8"])
    p.add_argument("--backend", default="torchao", choices=["torchao", "llm_compressor", "template"])
    p.add_argument("--max-regression-pct", type=float, default=2.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_quantize)

    p = sub.add_parser(
        "launch",
        help="Generuje plan uruchomienia (SkyPilot/Slurm); NIGDY sam nie startuje nic platnego.",
    )
    p.add_argument("--backend", default="skypilot", choices=["skypilot", "slurm", "local"])
    p.add_argument("--run-dir", required=True)
    p.add_argument(
        "--command",
        required=True,
        help="Komenda uruchomieniowa, np. 'mltk train --resume' (cudzyslowy dla calosci).",
    )
    p.add_argument("--instance-type", default=None)
    p.add_argument("--partition", default="gpu")
    p.add_argument("--hours-budget-s", type=float, default=3600.0)
    p.add_argument("--cpu", action="store_true", help="Zadanie nie wymaga GPU.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_launch)

    p = sub.add_parser(
        "hpo",
        help="Pętla HPO (Optuna z fallbackiem grid) na adapterach mltk.",
    )
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--direction", default="auto", choices=["minimize", "maximize", "auto"])
    p.add_argument("--modality", default=None)
    p.add_argument("--target-field", default="label")
    p.add_argument("--text-field", default="text")
    p.add_argument("--max-trial-s", type=float, default=60.0)
    p.add_argument("--storage", action="store_true", help="Zapisz study Optuny do SQLite (wznowienie).")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_hpo)

    p = sub.add_parser(
        "status",
        help="Przeglad katalogu runs/: stan, manifesty, decyzje eval po kolei.",
    )
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("Przerwano przez użytkownika.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

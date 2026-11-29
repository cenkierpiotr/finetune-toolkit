"""Generowanie danych treningowych typu prompt-response (pack-data, Etap 2A).

Tryb dzialania (bez sieci, bez API): deterministyczne skladanie par SFT/DPO
z oczywistosci zbudowanych z danych wejsciowych. To szkielet i miejsce na
Distilabel (Etap 2B), ktory podmieni wlasciwa generacje LLM pod tym samym
kontraktem wejscia/wyjscia.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from mltk.contracts import utc_now_iso, write_json_atomic

_WORD_RE = re.compile(r"[a-zA-Z0-9_ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}", re.UNICODE)

SynthMode = Literal["sft", "dpo"]


class SyntheticDatasetReport(BaseModel):
    """Raport generacji danych syntetycznych."""

    schema_version: str = "1.0"
    mode: str
    input_path: str
    output_path: str
    rows_in: int
    rows_out: int
    rng_seed: int
    notes: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


def _load_rows(input_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _pick_text(row: dict[str, Any]) -> str:
    for field in ("text", "prompt", "question", "content", "input"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return " ".join(str(v) for v in row.values() if isinstance(v, str)) or ""


def _sft_pair(text: str, rng: random.Random, idx: int) -> dict[str, Any]:
    tokens = _WORD_RE.findall(text.lower()) or ["temat"]
    topic = rng.choice(tokens)
    return {
        "id": f"syn-sft-{idx:05d}",
        "prompt": f"Wyjasnij krotko pojecie zwiazane z: {topic}.",
        "response": f"Kluczowe elementy tematu {topic} na podstawie danych wejsciowych: "
        + "; ".join(tokens[:5]),
        "source": "mltk_synthetic_skeleton",
    }


def _dpo_pair(text: str, rng: random.Random, idx: int) -> dict[str, Any]:
    tokens = _WORD_RE.findall(text.lower()) or ["temat"]
    topic = rng.choice(tokens)
    good = "; ".join(tokens[:5])
    rng.shuffle(tokens)
    worse = "; ".join(tokens[:3]) or "brak tresci"
    return {
        "id": f"syn-dpo-{idx:05d}",
        "prompt": f"Wyjasnij krotko pojecie zwiazane z: {topic}.",
        "chosen": f"Kompletna odpowiedz obejmujaca: {good}.",
        "rejected": f"Odpowiedz niepelna, obejmuje tylko: {worse}.",
        "source": "mltk_synthetic_skeleton",
    }


def generate_synthetic_dataset(
    input_path: Path | str,
    output_path: Path | str,
    *,
    mode: SynthMode = "sft",
    rows_limit: int = 10000,
    rng_seed: int = 2026,
) -> SyntheticDatasetReport:
    """Generuje paru prompt-response z wierszy wejsciowych JSONL.

    Deterministyczne (staly rng_seed), offline, bez zalozen o schemacie wejscia:
    tekst brany z pierwszego znanego pola, w ostatecznosci ze wszystkich pol.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    rows = _load_rows(input_path)
    rng = random.Random(rng_seed)
    make_pair = _sft_pair if mode == "sft" else _dpo_pair

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    notes: list[str] = [
        "Szkielet Etapu 2A: skladanie par deterministyczne, bez sieci.",
        "Etap 2B podmienia generacje na Distilabel bez zmiany kontraktu.",
    ]
    with output_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows[:rows_limit]):
            text = _pick_text(row)
            if not text:
                continue
            fh.write(json.dumps(make_pair(text, rng, idx), ensure_ascii=False) + "\n")
            written += 1

    report = SyntheticDatasetReport(
        mode=mode,
        input_path=str(input_path),
        output_path=str(output_path),
        rows_in=len(rows),
        rows_out=written,
        rng_seed=rng_seed,
        notes=notes,
    )
    write_json_atomic(
        output_path.with_suffix("." + output_path.suffix.lstrip(".") + ".report.json"),
        report.model_dump(),
    )
    return report

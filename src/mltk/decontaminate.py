"""Dekontaminacja datasetu (Data Gate v2, Etap 2B): MinHash-LSH.

Cel: wykrycie w danych treningowych tekstow bliskich pytaniom ze zbioru
ewaluacyjnego (test/benchmark), zanim dojdzie do nieswiadomego "sciagania"
wlasnym testem. Pelna kontrola zostaje w stdlib (hashlib + random), bez
zaleznosci od dedykowanych bibliotek, zeby modul dzialal wszedzie tak samo.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable

_WORD_SPLIT_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    """Normalizacja: lowercase i zwiniecie bialych znakow."""
    return _WORD_SPLIT_RE.sub(" ", text.strip()).lower()


def _make_shingles(text: str, num_shingles: int) -> list[str]:
    """N-gramy slow z znormalizowanego tekstu; krotkie teksty jako jeden shingle."""
    words = _normalize_text(text).split()
    if not words:
        return []
    if len(words) < num_shingles:
        return [" ".join(words)]
    return [
        " ".join(words[i : i + num_shingles])
        for i in range(len(words) - num_shingles + 1)
    ]


def _read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Czyta plik JSONL i zwraca liste wierszy."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def minhash_signature(
    tokens: list[str],
    num_perm: int = 128,
    seed: int = 1,
    hash_fn: Callable[[str], bytes] | None = None,
) -> list[int]:
    """Sygnatura MinHash: po `num_perm` permutacjach hasha, minimum po tokenach.

    Permutacja i: blake2b(token, person=bytes([i])) przemnozone przez
    (a_i, b_i) z deterministycznej tabeli RNG. Pusty zbior tokenow daje
    wektor zerowy, zeby wynik dal sie zawsze porownywac.
    """
    if not tokens:
        return [0] * num_perm

    rng = random.Random(seed)
    table_a = [rng.getrandbits(61) + 1 for _ in range(num_perm)]
    table_b = [rng.getrandbits(61) for _ in range(num_perm)]
    key_bytes = random.Random(seed + 9999).getrandbits(256).to_bytes(32, "big")

    sig: list[int] = []
    for i in range(num_perm):
        person = bytes([i % 256])
        min_val = 0xFFFFFFFFFFFFFFFF
        for token in tokens:
            if hash_fn is None:
                h = int.from_bytes(
                    hashlib.blake2b(
                        token.encode("utf-8"),
                        digest_size=8,
                        key=key_bytes,
                        person=person,
                    ).digest(),
                    "big",
                )
            else:
                h = int.from_bytes(hash_fn(token)[:8], "big")
            val = (h * table_a[i] + table_b[i]) & 0xFFFFFFFFFFFFFFFF
            if val < min_val:
                min_val = val
        sig.append(min_val)
    return sig


def lsh_buckets(signature: list[int], bands: int = 16, rows: int = 8) -> list[str]:
    """Dzieli sygnature na pasma i hashuje kazde do klucza bucketa."""
    buckets: list[str] = []
    for b in range(bands):
        band = signature[b * rows : (b + 1) * rows]
        band_bytes = b"".join(v.to_bytes(8, "big") for v in band)
        buckets.append(hashlib.blake2b(band_bytes, digest_size=8).hexdigest())
    return buckets


def build_lsh_index(
    entries: list[dict[str, Any]],
    num_perm: int = 128,
    bands: int = 16,
    rows: int = 8,
) -> dict[str, Any]:
    """Buduje indeks LSH dla wpisow [{"id": str, "tokens": list[str]}].

    Zwraca strukture JSON-friendly: klucze bucketow jako string, sygnatury
    jako listy stringow, zeby indeks dał sie zapisac i wczytac bez straty.
    """
    buckets: dict[str, list[str]] = {}
    signatures: dict[str, list[str]] = {}
    for entry in entries:
        eid = str(entry["id"])
        sig = minhash_signature(entry["tokens"], num_perm=num_perm)
        signatures[eid] = [str(v) for v in sig]
        for bk in lsh_buckets(sig, bands=bands, rows=rows):
            buckets.setdefault(bk, []).append(eid)
    return {
        "buckets": buckets,
        "signatures": signatures,
        "num_perm": num_perm,
        "bands": bands,
        "rows": rows,
    }


def query_candidates(index: dict[str, Any], tokens: list[str]) -> list[str]:
    """Id kandydatow dzielacych przynajmniej jeden pasmo bucketa."""
    sig = minhash_signature(tokens, num_perm=index["num_perm"])
    candidates: set[str] = set()
    for bk in lsh_buckets(sig, bands=index["bands"], rows=index["rows"]):
        if bk in index["buckets"]:
            candidates.update(index["buckets"][bk])
    return sorted(candidates)


def estimated_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    """Szacunek Jaccarda jako ulamek rownych pozycji sygnatur."""
    n = min(len(sig_a), len(sig_b))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if sig_a[i] == sig_b[i]) / n


def decontaminate_dataset(
    splits: dict[str, Path | str],
    eval_questions_path: Path | str,
    text_field: str = "text",
    question_field: str = "text",
    num_perm: int = 128,
    bands: int = 16,
    rows: int = 8,
    sim_threshold: float = 0.5,
    num_shingles: int = 5,
    top_k_show: int = 5,
) -> dict[str, Any]:
    """Glowna funkcja: porownuje rekordy splitow z pytaniami zbioru eval.

    Kazdy rekord kazdego splitu dostaje sygnature MinHash swoich shingli
    i jest porownywany z pytaniami eval przez LSH + szacowany Jaccard.
    Rekord o podobieństwie >= sim_threshold to konflikt: wyglada na
    przeciecie materialu treningowego z materialem testowym.

    Raport nie nosi surowych textow: tylko prefiks 60 znakow konfliktu,
    zeby wynik dał sie bezpiecznie wkleic w issue/PR.
    """
    notes: list[str] = []

    eval_records = _read_jsonl(eval_questions_path)
    eval_entries: list[dict[str, Any]] = []
    for idx, rec in enumerate(eval_records):
        q_text = rec.get(question_field)
        shingles = _make_shingles(q_text, num_shingles) if isinstance(q_text, str) and q_text.strip() else []
        eval_entries.append({"id": str(idx), "tokens": shingles})

    index = build_lsh_index(eval_entries, num_perm=num_perm, bands=bands, rows=rows)

    scanned: dict[str, int] = {}
    conflicts: list[dict[str, Any]] = []
    skipped_no_text = 0

    for split_name, split_path in splits.items():
        records = _read_jsonl(split_path)
        scanned[split_name] = len(records)
        for rec_idx, rec in enumerate(records):
            text = rec.get(text_field)
            if not isinstance(text, str) or not text.strip():
                skipped_no_text += 1
                continue
            shingles = _make_shingles(text, num_shingles)
            if not shingles:
                skipped_no_text += 1
                continue
            sig = minhash_signature(shingles, num_perm=num_perm)
            best_sim = 0.0
            best_match_idx = -1
            for cand_id in query_candidates(index, shingles):
                cand_sig = [int(x) for x in index["signatures"][cand_id]]
                sim = estimated_jaccard(sig, cand_sig)
                if sim > best_sim:
                    best_sim = sim
                    best_match_idx = int(cand_id)
            if best_sim >= sim_threshold:
                conflicts.append(
                    {
                        "split": split_name,
                        "index": rec_idx,
                        "best_match_question_index": best_match_idx,
                        "estimated_similarity": round(best_sim, 4),
                        "text_prefix": text[:60],
                    }
                )

    if skipped_no_text:
        notes.append(
            f"Pominieto {skipped_no_text} rekordow bez pola tekstowego/pustych (zliczone w scanned, nie analizowane)."
        )

    conflicts.sort(key=lambda c: c["estimated_similarity"], reverse=True)
    conflict_count = len(conflicts)
    return {
        "status": "PASS" if conflict_count == 0 else "FAIL",
        "eval_questions": len(eval_records),
        "scanned": scanned,
        "conflicts": conflicts[:top_k_show],
        "conflict_count": conflict_count,
        "threshold": sim_threshold,
        "num_perm": num_perm,
        "bands": bands,
        "rows": rows,
        "notes": notes,
    }

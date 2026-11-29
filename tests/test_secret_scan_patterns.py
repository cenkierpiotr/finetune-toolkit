"""Testy wzorcow skanera sekretow (scripts/secret_scan.py) na syntetycznych tokenach.

Wszystkie tokeny sa w 100% syntetyczne (budowane dynamicznie z powtarzalnych
fragmentow), zaden nie jest prawdziwym kredencjalem.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET_SCAN_SCRIPT = REPO_ROOT / "scripts" / "secret_scan.py"


def _load_secret_scan_module():
    spec = importlib.util.spec_from_file_location("secret_scan_patterns", SECRET_SCAN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rules_for(scanner, line: str) -> set[str]:
    return {name for name, pattern in scanner.SECRET_RULES if pattern.search(line)}


def _scan_text(scanner, tmp_path: Path, filename: str, text: str) -> list[dict]:
    target = tmp_path / filename
    target.write_text(text + "\n", encoding="utf-8")
    return scanner.scan_directory(tmp_path)


def test_github_pat_patterns(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2"  # 24 znaki po prefiksie
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"GITHUB_TOKEN={tok}")
    rules = {item["rule"] for item in findings}
    assert "github_pat" in rules


def test_github_fine_grained_pat(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "github_pat_" + "11AaBbCcDdEeFf0123456789ABCDEF_"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"token: {tok}")
    rules = {item["rule"] for item in findings}
    assert "github_fine_grained_pat" in rules


def test_slack_token(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "xoxb-" + "123456789012-ABCDEFabcdef"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"SLACK={tok}")
    rules = {item["rule"] for item in findings}
    assert "slack_token" in rules


def test_google_api_key(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"key={tok}")
    rules = {item["rule"] for item in findings}
    assert "google_api_key" in rules


def test_gitlab_pat(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "glpat-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"GL={tok}")
    rules = {item["rule"] for item in findings}
    assert "gitlab_pat" in rules


def test_pypi_token(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "pypi-" + "AgEIcHlwaS5vcmc" + "A1b2C3d4E5f6"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"PYPI={tok}")
    rules = {item["rule"] for item in findings}
    assert "pypi_token" in rules


def test_sentry_dsn(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    # DSN budowany dynamicznie, aby sam plik testu (skanowany w ramach repo)
    # nie zawieral literalnego, spelniajacego wzorzec napisu.
    dsn = "https://" + "0123456789abcdef" + "@" + "fedcba9876543210" + ".ingest." + "sentry.io/" + "42"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"SENTRY_DSN={dsn}")
    rules = {item["rule"] for item in findings}
    assert "sentry_dsn" in rules


def test_anthropic_oauth_token(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "sk-ant-oat01-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"OAUTH={tok}")
    rules = {item["rule"] for item in findings}
    assert "anthropic_oauth" in rules


def test_npm_token(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "npm_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"NPM_TOKEN={tok}")
    rules = {item["rule"] for item in findings}
    assert "npm_token" in rules


def test_openai_key_positive(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    tok = "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    findings = _scan_text(scanner, tmp_path, "leak.txt", f"OPENAI_API_KEY={tok}")
    rules = {item["rule"] for item in findings}
    assert "openai_key" in rules
    tok2 = "sk-" + "a1B2c3D4e5F6g7H8i9J0k1L2"
    assert "openai_key" in _rules_for(scanner, tok2)


def test_openai_key_no_false_positive_on_cli_flags(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    negatives = [
        'p.add_argument("--free-disk-gb", type=float, default=None)',
        "--free-disk-gb 20",
        "disk-gb",
        "free disk space sk-gb limit 20 chars here",
        "reserve more disk-gb-space-20-extra-tokens-padding",
    ]
    for line in negatives:
        assert not _rules_for(scanner, line), f"FP dla: {line!r}"


def test_key_file_by_extension(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    (tmp_path / "server.pem").write_text("-----BEGIN CERTIFICATE-----\nsyntetyk\n", encoding="utf-8")
    (tmp_path / "signing.key").write_text("syntetyk\n", encoding="utf-8")
    (tmp_path / "id_rsa").write_text("ssh-rsa AAAA syntetyk\n", encoding="utf-8")
    (tmp_path / ".netrc").write_text("machine example.com\n", encoding="utf-8")
    (tmp_path / "cert.p12").write_bytes(b"\x00\x01\x02 syntetyk\x00")
    findings = scanner.scan_directory(tmp_path)
    rules = {item["rule"] for item in findings}
    assert "key_file" in rules
    by_name = {item["file"] for item in findings if item["rule"] == "key_file"}
    assert {"server.pem", "signing.key", "id_rsa", ".netrc", "cert.p12"} <= by_name


def test_key_file_ignores_placeholder_names(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    (tmp_path / "example.pem").write_text("x\n", encoding="utf-8")
    findings = scanner.scan_directory(tmp_path)
    assert all(item["rule"] != "key_file" for item in findings), findings


def test_id_rsa_public_key_not_flagged(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    (tmp_path / "id_rsa.pub").write_text("ssh-rsa AAAA syntetyk\n", encoding="utf-8")
    findings = scanner.scan_directory(tmp_path)
    assert all(item["rule"] != "key_file" for item in findings), findings


def test_ordinary_text_clean(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()
    text = "\n".join(
        [
            "print('hello world')",
            "uwaga: dysk-gb oraz task-sk-gb to nie sekrety",
            "OPENAI_API_KEY=twoj_klucz_example",
            "api_key = 'xxx-placeholder-xxx'",
        ]
    )
    findings = _scan_text(scanner, tmp_path, "notes.txt", text)
    assert findings == [], findings

# Contributing to ml-training-kit

Thank you for your interest in improving ml-training-kit. This document covers the development setup, how to run the checks, and what every pull request must satisfy before review.

## Development setup

Requirements:

- Python 3.12 or newer
- git

Create a working copy and install the package with the development extras:

```bash
git clone https://github.com/cenkierpiotr/ml-training-kit-2.git
cd ml-training-kit-2
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The `dev` extra installs `pytest` and everything needed to run the test suite locally.

## Running the tests

From the repository root:

```bash
python3 -m pytest -q
```

All 139 tests must pass. The suite covers the CLI, the method catalog, the selector, the data quality gates, the trainer (including the interrupt-and-resume path), export, the experiment loop, the privacy hook, and the secret scanner.

## Secret scan

The repository must never contain credentials. Run the scanner before every commit and pull request:

```bash
python3 scripts/secret_scan.py .
```

The scan must exit with code 0. It looks for accidental tokens (Hugging Face, OpenAI, Anthropic, W&B, AWS, RunPod), private key blocks, and similar patterns. If the scanner finds something, remove the secret from your branch and rotate the credential if it was ever valid.

## Pull request rules

Every pull request must meet all of the following:

1. **Green tests**: `python3 -m pytest -q` passes with no failures.
2. **No secrets**: `python3 scripts/secret_scan.py .` exits 0, and no real credential appears anywhere in the diff.
3. **No em-dash in docs and generated text**: documentation files and user-facing output must not contain the em-dash character (U+2014). Use a regular hyphen or rephrase the sentence instead. Several automated tests enforce this rule.
4. **Atomic scope**: one logical change per pull request. Keep unrelated refactors in separate branches.
5. **Description**: explain what changed, why, and how you verified it (commands you ran and their results).

## Commit messages

Use Conventional Commits. The commit header follows the pattern:

```
<type>(<scope>): <short summary>
```

Common types:

- `feat`: a new feature or command
- `fix`: a bug fix
- `docs`: documentation only
- `test`: tests only
- `refactor`: code change that neither fixes a bug nor adds a feature
- `chore`: maintenance, tooling, CI configuration

Examples:

```
feat(cli): add stop-loss guard to the training supervisor
fix(trainer): preserve RNG state in interrupt-and-resume path
docs: expand the beginner tutorial with a troubleshooting section
```

## Where to report issues

- Bugs and feature requests: [GitHub Issues](https://github.com/cenkierpiotr/ml-training-kit-2/issues)
- Questions and general discussion: [GitHub Discussions](https://github.com/cenkierpiotr/ml-training-kit-2/discussions)
- Security vulnerabilities: see [SECURITY.md](SECURITY.md). Please do not open public issues for security reports.

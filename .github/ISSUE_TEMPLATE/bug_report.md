---
name: Bug report
about: Report something in finetune-toolkit that is broken or behaves incorrectly
title: "[Bug]: "
labels: ["bug"]
assignees: []
body:
  - type: markdown
    attributes:
      value: |
        Thanks for taking the time to report a bug. Fill in the sections below so we can reproduce and fix the problem.
  - type: textarea
    id: what-happened
    attributes:
      label: What happened?
      description: A clear description of the bug and what you expected to happen instead.
      placeholder: The command exits with code 1 after step 3, but I expected a report file.
    validations:
      required: true
  - type: textarea
    id: command
    attributes:
      label: Command you ran
      description: The exact mltk command, with arguments.
      placeholder: mltk dataset-eval --train examples/train.jsonl --test examples/test.jsonl --required-fields text,label --json
      render: shell
    validations:
      required: true
  - type: textarea
    id: output
    attributes:
      label: Full command output
      description: Paste the complete output, including the traceback if there is one. Remove any tokens or private paths first.
      render: text
    validations:
      required: true
  - type: textarea
    id: doctor
    attributes:
      label: mltk doctor --json output
      description: Run `mltk doctor --json` and paste the JSON here. It reports your hardware and package profile, which makes most hardware-related bugs reproducible for us.
      render: json
    validations:
      required: true
  - type: input
    id: python-version
    attributes:
      label: Python version
      description: Output of `python3 --version`.
      placeholder: Python 3.12.3
    validations:
      required: true
  - type: input
    id: os
    attributes:
      label: Operating system
      description: Distribution and version, or macOS/Windows version.
      placeholder: Ubuntu 24.04
    validations:
      required: true
  - type: input
    id: mltk-version
    attributes:
      label: finetune-toolkit version
      description: Output of `pip show finetune-toolkit` or the repo commit you run from.
      placeholder: 0.1.0
    validations:
      required: true
  - type: checkboxes
    id: checks
    attributes:
      label: Before submitting
      options:
        - label: I ran `mltk doctor --json` and attached its output.
          required: true
        - label: I removed any secrets, tokens, or private data paths from this report.
          required: true
        - label: I checked existing issues and this bug has not been reported yet.
          required: true

---
name: Feature request
about: Suggest a new method, command, pack, or improvement for finetune-toolkit
title: "[Feature]: "
labels: ["enhancement"]
assignees: []
body:
  - type: markdown
    attributes:
      value: |
        Thanks for the suggestion. Describe the problem you want solved before jumping to the solution.
  - type: textarea
    id: problem
    attributes:
      label: What problem would this solve?
      description: Describe the situation where the current tooling falls short.
      placeholder: I train on a small GPU and the planner does not account for my specific memory budget.
    validations:
      required: true
  - type: textarea
    id: solution
    attributes:
      label: What solution do you propose?
      description: Describe the behavior or command you would like to see.
    validations:
      required: true
  - type: textarea
    id: alternatives
    attributes:
      label: Alternatives you considered
      description: Other tools, workarounds, or configs you already tried.
    validations:
      required: false
  - type: dropdown
    id: area
    attributes:
      label: Affected area
      options:
        - CLI commands
        - Method catalog / selector
        - Data quality gates
        - Training and supervision
        - Evaluation / export
        - Backends and packs
        - Skills and personas (Claude Code plugin)
        - Documentation
        - Other
    validations:
      required: true
  - type: checkboxes
    id: checks
    attributes:
      label: Before submitting
      options:
        - label: I checked existing issues and discussions and this feature has not been requested yet.
          required: true

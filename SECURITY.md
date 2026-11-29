# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

Only the latest released minor version receives security fixes. Older versions are not supported.

## Reporting a Vulnerability

Please report security vulnerabilities privately. Do not open a public GitHub issue for a security problem.

Preferred channel: use the private vulnerability reporting form on GitHub:

1. Go to the repository Security tab: https://github.com/cenkierpiotr/ml-training-kit-2/security
2. Choose "Report a vulnerability" and fill in the details.

Reports submitted this way can be turned into a GitHub Security Advisory and, when a fix is released, published with credit to the reporter.

Alternative channel: email cenkierpiotr@users.noreply.github.com with a description of the issue, reproduction steps, and any proof of concept.

Include in your report:

- The affected component (CLI command, module, or file path).
- Steps to reproduce or a proof of concept.
- The potential impact and how you think it could be exploited.
- Any suggested mitigation, if you have one.

## Responsible Disclosure

We follow a 90 day responsible disclosure timeline:

- We acknowledge reports within 7 days.
- We aim to provide an assessment and a fix plan within 30 days.
- Fixes for confirmed vulnerabilities are released within 90 days of the report.
- Public disclosure happens after the fix is released, coordinated with the reporter.

Please give us a reasonable chance to fix the issue before making details public, and avoid exploiting the vulnerability beyond what is needed to demonstrate it.

## Scope

The security policy covers the code and configuration in this repository: the `mltk` CLI package, training runners, hooks, CI configuration, and documentation. Issues in third-party dependencies should be reported to the upstream projects, though we welcome a heads-up so we can pin or patch affected versions faster.

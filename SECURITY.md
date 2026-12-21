# Security Policy

thermosim is a scientific simulation package that runs locally and opens no network services except the optional Streamlit dashboard on localhost.

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x | yes |

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's "Report a vulnerability" (private security advisory) on the repository. Expect an acknowledgement within 7 days.

YAML configs are loaded with `yaml.safe_load`; do not run configs or result files from untrusted sources in privileged environments.

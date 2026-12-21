# Contributing

Thank you for helping improve thermosim.

## Set up

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m playwright install chromium   # only for the browser tests
```

## Before you open a pull request

1. `ruff check src tests` passes.
2. `pytest` passes (unit tests and Streamlit AppTests).
3. `pytest -m e2e` passes if you changed the dashboard.
4. `thermosim validate --quick` reports `ALL CHECKS PASSED`.
5. New physics comes with a test against an exact or published result, and the README states its limits.

## Rules for results

- Report measured numbers, never expected ones. If a benchmark fails, say so.
- Keep units explicit: SI for the heat equation, reduced Lennard-Jones units for MD, J = k_B = 1 for Ising.
- Every experiment must be reproducible from a YAML file and a seed.

## Reporting bugs and ideas

Use the issue templates. Include the config, the seed, `thermosim --version` and your platform.

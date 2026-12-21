"""Experiment registry and runner.

An experiment is defined by a YAML file with at least ``experiment:`` (a key
of :data:`REGISTRY`), ``name:`` and model parameters. Optional ``quick:``
holds overrides for a fast smoke run (tests, CI, ``--quick``).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from thermosim.core.io import save_result
from thermosim.experiments import gas_exp, irreversibility, md_exp, misc_exp
from thermosim.experiments.common import Outcome, apply_style, merged_config, save_figures

REGISTRY = {
    "free_expansion": gas_exp.run,
    "lj_nve": md_exp.run_nve,
    "nose_hoover": md_exp.run_nvt,
    "heat_rod": misc_exp.run_heat,
    "brownian": misc_exp.run_brownian,
    "ising_scan": misc_exp.run_ising,
    "gillespie": misc_exp.run_gillespie,
    "irreversibility": irreversibility.run,
}

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() and (CONFIG_DIR / p.name).exists():
        p = CONFIG_DIR / p.name
    cfg = yaml.safe_load(p.read_text())
    if "experiment" not in cfg or cfg["experiment"] not in REGISTRY:
        raise ValueError(f"{p}: 'experiment' must be one of {sorted(REGISTRY)}")
    cfg.setdefault("name", p.stem)
    return cfg


def list_configs() -> list[Path]:
    return sorted(CONFIG_DIR.glob("*.yaml"))


def run_config(cfg: dict[str, Any], outdir: str | Path | None = "results", quick: bool = False, fmt: str = "npz") -> tuple[Outcome, Path | None]:
    """Run one experiment; save arrays, summary, metadata and figures."""
    apply_style()
    full = merged_config(cfg, quick)
    t0 = time.perf_counter()
    outcome = REGISTRY[full["experiment"]](full)
    elapsed = time.perf_counter() - t0
    outcome.summary["runtime_s"] = elapsed
    outcome.summary["checks"] = [c.as_dict() for c in outcome.checks]
    outcome.summary["quick"] = quick
    path = None
    if outdir is not None:
        path = Path(outdir) / (full["name"] + ("_quick" if quick else ""))
        save_result(path, outcome.arrays, outcome.summary, full, fmt=fmt)
        save_figures(outcome.figures, path / "figures")
    return outcome, path

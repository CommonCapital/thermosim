"""Shared helpers for experiments: config handling, checks and plot style."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#7b4b94", "#5c6670"]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
            "font.size": 10,
            "axes.titlesize": 11,
            "legend.frameon": False,
        }
    )


@dataclass
class Check:
    """One acceptance check: measured value against a proposed threshold."""

    name: str
    measured: float
    threshold: float
    comparison: str = "<"  # "<" means measured must be below threshold
    note: str = ""

    @property
    def passed(self) -> bool:
        m = self.measured
        if m is None or (isinstance(m, float) and np.isnan(m)):
            return False
        return m < self.threshold if self.comparison == "<" else m > self.threshold

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "measured": float(self.measured),
            "threshold": float(self.threshold),
            "comparison": self.comparison,
            "passed": bool(self.passed),
            "note": self.note,
        }


@dataclass
class Outcome:
    """What an experiment returns: arrays, scalar summary, checks and figures."""

    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    figures: dict[str, Any] = field(default_factory=dict)  # name -> matplotlib Figure


def merged_config(config: dict, quick: bool) -> dict:
    """Apply the ``quick:`` override block (used by tests and CI) if requested."""
    cfg = copy.deepcopy(config)
    over = cfg.pop("quick", {}) or {}
    if quick:
        _deep_update(cfg, over)
    return cfg


def _deep_update(base: dict, over: dict) -> None:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def save_figures(figs: dict, outdir: Path) -> list[str]:
    outdir.mkdir(parents=True, exist_ok=True)
    names = []
    for name, fig in figs.items():
        path = outdir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        names.append(str(path))
    return names

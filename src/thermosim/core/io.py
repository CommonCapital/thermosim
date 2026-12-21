"""Result storage with provenance metadata.

Each experiment writes into ``results/<name>/``:

* ``data.npz`` (or ``data.h5``): arrays,
* ``summary.json`` and ``summary.csv``: scalar results and checks,
* ``metadata.json``: configuration, seed, software versions and hardware.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np


def environment_info() -> dict[str, Any]:
    """Software versions and hardware, recorded with every result."""
    import numba
    import scipy

    from thermosim import __version__

    return {
        "thermosim": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_result(
    outdir: str | Path,
    arrays: dict[str, np.ndarray],
    summary: dict[str, Any],
    config: dict[str, Any],
    fmt: str = "npz",
) -> Path:
    """Write arrays, summary and metadata; return the output directory."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if fmt == "h5":
        import h5py

        with h5py.File(out / "data.h5", "w") as h:
            for k, v in arrays.items():
                h.create_dataset(k, data=v, compression="gzip" if v.size > 1000 else None)
            h.attrs["config"] = json.dumps(_jsonable(config))
    else:
        np.savez_compressed(out / "data.npz", **arrays)
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2) + "\n")
    flat = _flatten(_jsonable(summary))
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value"])
        for k, v in flat.items():
            w.writerow([k, v])
    meta = {"config": _jsonable(config), "environment": environment_info()}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to dotted keys; long lists are abbreviated."""
    if isinstance(d, dict):
        flat: dict[str, Any] = {}
        for k, v in d.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return flat
    if isinstance(d, list) and len(d) > 20:
        return {prefix: f"<list of {len(d)}>"}
    return {prefix: d}


def load_result(outdir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load arrays and summary saved by :func:`save_result`."""
    out = Path(outdir)
    if (out / "data.npz").exists():
        with np.load(out / "data.npz") as z:
            arrays = {k: z[k] for k in z.files}
    else:
        import h5py

        with h5py.File(out / "data.h5", "r") as h:
            arrays = {k: h[k][()] for k in h.keys()}
    summary = json.loads((out / "summary.json").read_text())
    return arrays, summary

"""
Saved results of the notebooks, so a section is computed once and then only read.
Each section is stored in results/<method>_<scenario>/<notebook>/<section>.json
(numbers, tracked in git) and <section>.npz (arrays, not tracked), with the git
commit, the date and a hash of the settings it was run with. A saved section is
reused only if the settings are the same; otherwise it is computed again.
"""
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _plain(x):
    """numpy values and tuples to plain JSON types (dict keys become strings)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def settings_hash(settings):
    return hashlib.sha1(json.dumps(_plain(settings or {}), sort_keys=True, default=str).encode()).hexdigest()[:12]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def results_dir(method, scenario, notebook):
    d = ROOT / "results" / f"{method}_{scenario}" / notebook
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(method, scenario, notebook, section, numbers, arrays=None, settings=None):
    d = results_dir(method, scenario, notebook)
    meta = dict(section=section, settings_hash=settings_hash(settings), settings=_plain(settings or {}),
                has_arrays=bool(arrays), commit=git_commit(), date=datetime.datetime.now().isoformat(timespec="seconds"))
    with open(d / f"{section}.json", "w") as f:
        json.dump(dict(meta=meta, numbers=_plain(numbers)), f, indent=1)
    if arrays:
        np.savez_compressed(d / f"{section}.npz", **arrays)
    print(f"saved -> {d / section}.json" + (" + .npz" if arrays else ""))


def load(method, scenario, notebook, section, settings=None):
    """(numbers, arrays) of a saved section, or None if missing or saved with other settings."""
    d = results_dir(method, scenario, notebook)
    js = d / f"{section}.json"
    if not js.exists():
        return None
    with open(js) as f:
        r = json.load(f)
    if r["meta"]["settings_hash"] != settings_hash(settings):
        print(f"{section}: saved with other settings, computed again")
        return None
    npz = d / f"{section}.npz"
    if not npz.exists() and r["meta"].get("has_arrays"):
        return None
    arrays = dict(np.load(npz)) if npz.exists() else {}
    print(f"{section}: loaded (commit {r['meta']['commit']}, {r['meta']['date']})")
    return r["numbers"], arrays


def cached(method, scenario, notebook, section, run_fn, settings=None, rerun=False):
    """run_fn() -> (numbers, arrays). Reads the saved section unless rerun or the settings changed."""
    if not rerun:
        r = load(method, scenario, notebook, section, settings)
        if r is not None:
            return r
    numbers, arrays = run_fn()
    save(method, scenario, notebook, section, numbers, arrays, settings)
    return _plain(numbers), arrays or {}
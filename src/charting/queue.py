"""
A list of charting runs from an experiment file, one at a time (each in its own process, so the GPU memory is
freed), skipping the runs that already have metrics.json: after a stop the queue starts again where it was.

    python -m src.charting.queue experiments/<input|architectures|losses>.json [--dry]

Experiment file:
    {
      "scenarios": ["urbancircle_d1"],
      "seeds": [0],
      "base": {"model": {"size": "M"}},                 changes from configs/charting.json, for every run
      "runs": {"base": {}, "tf": {"model": {"head": "tf"}}},          named runs, and/or
      "grid": {"model.size": ["S", "M", "L"]}           every combination, for every named run
    }
Run names: <run>_<grid values>_s<seed>, e.g. cnn_mlp_S_s0.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

from src.charting.train import ROOT, DEFAULT, merge, set_path


def expand(exp):
    """Named runs x grid combinations (either may be missing) x scenarios x seeds."""
    base = exp.get("base", {})
    named = {k: merge(base, v) for k, v in exp.get("runs", {"": {}}).items()}
    keys = list(exp.get("grid", {}))
    combos = list(itertools.product(*[exp["grid"][k] for k in keys])) if keys else [()]
    runs = {}
    for name, cfg0 in named.items():
        for vals in combos:
            cfg = json.loads(json.dumps(cfg0))
            for k, v in zip(keys, vals):
                set_path(cfg, k, json.dumps(v))
            runs["_".join([name] * bool(name) + [str(v) for v in vals])] = cfg
    out = []
    for sc in exp["scenarios"]:
        for name, over in runs.items():
            for sd in exp.get("seeds", [0]):
                cfg = merge(merge(DEFAULT, over), {"train": {"seed": sd}})
                out.append((sc, f"{name}_s{sd}", cfg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    exp = json.loads(Path(a.experiment).read_text())
    todo = expand(exp)
    print(f"{a.experiment}: {len(todo)} runs", flush=True)
    cfg_dir = ROOT / "results" / "charting" / "_queue"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for i, (sc, name, cfg) in enumerate(todo, 1):
        done = (ROOT / "results" / "charting" / sc / name / "metrics.json").exists()
        print(f"[{i}/{len(todo)}] {sc} {name}" + ("  (done, skipped)" if done else ""), flush=True)
        if done or a.dry:
            continue
        f = cfg_dir / f"{sc}_{name}.json"
        f.write_text(json.dumps(cfg))
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "src.charting.train", "--scenario", sc, "--name", name,
                            "--config", str(f)], cwd=ROOT)
        print(f"    exit {r.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

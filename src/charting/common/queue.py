"""
A list of charting runs from an experiment file, one at a time (each in its own process, so the GPU memory is
freed), skipping the runs that already have metrics.json: after a stop the queue starts again where it was.

    python -m src.charting.common.queue old/experiments/csi/half_right.json [--dry]      (the screening files are in old/experiments/)

Experiment file:
    {
      "pipeline": "csi",                                csi | feat (a run may set its own "pipeline")
      "scenarios": ["rural_circle"],
      "seeds": [0],
      "base": {"model": {"size": "M"}},                 changes from configs/<pipeline>.json, for every run
      "runs": {"cnn_mlp": {"model": {"row": "cnn"}}},    named runs, and/or
      "grid": {"model.size": ["S", "M", "L"]}           every combination, for every named run
    }
Run names: <run>_<grid values>_s<seed>, e.g. cnn_mlp_S_s0, saved in results/charting/<scenario>/<pipeline>/.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

from src.charting.common.data import ROOT
from src.charting.common.train import default_config, merge, set_path


def expand(exp):
    """Named runs x grid combinations (either may be missing) x scenarios x seeds -> (scenario, pipeline, name, cfg)."""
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
            p = over.pop("pipeline", exp.get("pipeline"))
            for sd in exp.get("seeds", [0]):
                cfg = merge(merge(default_config(p), over), {"train": {"seed": sd}, "pipeline": p})
                out.append((sc, p, f"{name}_s{sd}", cfg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    todo = expand(json.loads(Path(a.experiment).read_text()))
    print(f"{a.experiment}: {len(todo)} runs", flush=True)
    cfg_dir = ROOT / "results" / "charting" / "_queue"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for i, (sc, p, name, cfg) in enumerate(todo, 1):
        done = (ROOT / "results" / "charting" / sc / p / name / "metrics.json").exists()
        print(f"[{i}/{len(todo)}] {sc} {p}/{name}" + ("  (done, skipped)" if done else ""), flush=True)
        if done or a.dry:
            continue
        f = cfg_dir / f"{sc}_{p}_{name}.json"
        f.write_text(json.dumps(cfg))
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "src.charting.common.train", "--pipeline", p, "--scenario", sc,
                            "--name", name, "--config", str(f)], cwd=ROOT)
        print(f"    exit {r.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

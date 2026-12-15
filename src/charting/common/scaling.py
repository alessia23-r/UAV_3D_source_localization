"""
Study on the complexity: the network of a model already chosen, made narrower or wider with everything else unchanged
(layers, kernel, learning rate, batch, steps, loss, calibration network), so only its size can change the error.
The calibration network is the one chosen for the model (calibration.json, validation.sh), as in crossval.py and final.py,
so --best waits for it.

    python -m src.charting.common.scaling results/charting/plain_circle/feat/half_array_gru_M_s0       one or more runs
    python -m src.charting.common.scaling --best [--scenario rural_lawn] [--model feat_gru]            the best trials

A factor multiplies the filters of the encoder, the summary of a waypoint and the width of the head (mlp neurons, gru and
lstm memory, Transformer width, rounded to a multiple of its attention heads). Factor 1 is the run itself, not trained
again: its chart (chart.npz) placed with the chosen calibration network, in <run>/size_1/ (the run of the tuning used the
usual one). The errors are on the val sources, as in the tuning. Parameters and FLOP are written for the large network
(params, flops_max, flops_mean), for the calibration network (params_calib, flops_calib) and for the two together
(*_total). One network at a time on every visible GPU; the same command again does only what is missing.

Output in <run>/size_<factor>/: the same files as a trial of the tuning. A training saves its state every 30 minutes
(<run>/size_<factor>/resume.pt, removed at the end), so a job stopped by its time limit goes on from there.
The profile of the run itself (factor 1) goes to <run>/profile/ (complexity.profile: TensorBoard traces, times per part).
--test: only factor 0.25 with 100 steps, in <run>/size_test/, and the profile in <run>/profile_test/, to see that
everything works.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.charting.common import train
from src.charting.common.blocks import sizes
from src.charting.common.calib_tuning import best_folders
from src.charting.common.complexity import network_cost, profile
from src.charting.common.crossval import run_config
from src.charting.common.tuning import RESUME_EVERY, mean_links, measure, run_jobs, short, visible_gpus

FACTORS = (0.25, 0.5, 2)
WIDTH = dict(mlp="hh", gru="hg", lstm="hg", tf="dm")                   # width of every head


def scaled(cfg, factor):
    """Config of the same network with its widths multiplied by the factor."""
    m = cfg["model"]
    sz = sizes(m["size"], m.get("dims"))
    dims = {k: max(1, round(sz[k] * factor)) for k in ("nf", "ro", WIDTH[m["head"]])}
    if m["head"] == "tf":
        dims["dm"] = max(1, round(sz["dm"] * factor / sz["th"])) * sz["th"]
    return train.merge(cfg, {"model": {"dims": {**(m.get("dims") or {}), **dims}}})


def one_size(cfg, data, out, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    cost = network_cost(cfg, data["X"].shape[2], data["mask"].shape[1], mean_links(data))
    log = train.Log(out / "log.txt")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res = train.Resume(out / "resume.pt", RESUME_EVERY)
    Z, net, info = train.fit(cfg, data["X"], data["mask"], data["pos"], data["split"], log, device, data["cols"],
                             scale=data["scale"], resume=res)
    if not np.isfinite(Z).all():
        raise RuntimeError("the training diverged")
    met, err = measure(cfg, data, Z, net, info, cost, device)
    train.save(out, met, err, Z, net)
    res.remove()
    log(f"median {met['median']:.2f}  p90 {met['p90']:.2f}  MAE {met['mae']:.2f} m  |  {met['params'] / 1e6:.2f} M parameters, "
        f"{met['flops_max'] / 1e9:.2f} GFLOP per source  |  {met['train_s']:.0f} s")
    return met


def size_one(run, data, out, device=None):
    """Factor 1 without training: the chart of the run placed with the calibration network of run_config, and the costs
    with that network. Times and memory stay those of the run (the calibration network does not change them)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = run_config(run)
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    Z = np.load(run / "chart.npz")["Z"]
    met, err = train.evaluate(Z, data["pos"], data["split"], data["mask"], cfg, device)
    cost = network_cost(cfg, data["X"].shape[2], data["mask"].shape[1], mean_links(data))
    met = dict(json.loads((run / "metrics.json").read_text()), **met, **cost)
    np.savez(out / "errors.npz", **err, keep=data["keep"])
    (out / "metrics.json").write_text(json.dumps(met, indent=2))
    train.Log(out / "log.txt")(f"size 1: chart of {short(run)} with the calibration network {cfg['calib'].get('net')}: median "
                               f"{met['median']:.2f} m, {met['params_total'] / 1e6:.3f} M parameters with the calibration network")
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--best", action="store_true", help="best trial of every study of the tuning")
    ap.add_argument("--scenario", default=None, help="with --best: only this scenario")
    ap.add_argument("--model", default=None, help="with --best: only this model, e.g. feat_gru")
    ap.add_argument("--test", action="store_true", help="only factor 0.25 with 100 steps")
    ap.add_argument("--factor", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    folder = lambda r, f: r / ("size_test" if a.test else f"size_{f:g}")                    # noqa: E731
    pfolder = lambda r: r / ("profile_test" if a.test else "profile")                        # noqa: E731
    if a.factor is not None or a.profile:                             # one job, started below
        cfg = run_config(a.runs[0])                                   # with the chosen calibration network
        if a.profile:
            profile(cfg, train.load(cfg["scenario"], cfg), pfolder(a.runs[0]))
            return
        if a.factor == 1:
            size_one(a.runs[0], train.load(cfg["scenario"], cfg), folder(a.runs[0], 1))
            return
        cfg = scaled(cfg, a.factor)
        if a.test:
            cfg["train"]["steps"] = 100
        one_size(cfg, train.load(cfg["scenario"], cfg), folder(a.runs[0], a.factor))
        return
    runs = [r.resolve() for r in a.runs + (best_folders(a.scenario, a.model) if a.best else [])]
    if not runs:
        raise SystemExit("no run: give the folders, or --best after the tuning")
    missing = [short(r) for r in runs if not (r / "calibration.json").exists()]
    if missing and not a.test:
        raise SystemExit("no calibration network chosen yet (validation.sh) for " + ", ".join(map(str, missing)))
    sizes = (0.25,) if a.test else (1, *FACTORS)
    todo = [(r, f) for r in runs for f in sizes if not (folder(r, f) / "metrics.json").exists()]
    prof = [r for r in runs if not (pfolder(r) / "summary.json").exists()]
    print(f"{len(runs)} models, {len(prof)} profiles, {len(todo)} networks to train, GPU {visible_gpus() or 'none'}", flush=True)
    for r in prof:
        pfolder(r).mkdir(exist_ok=True)
    for r, f in todo:
        folder(r, f).mkdir(exist_ok=True)
    t = ["--test"] if a.test else []
    bad = run_jobs([(f"{short(r)} profile", [r, "--profile", *t], pfolder(r) / "job.out") for r in prof]
                   + [(f"{short(r)} x {f:g}", [r, "--factor", f, *t], folder(r, f) / "job.out") for r, f in todo],
                   "src.charting.common.scaling")
    for r in runs:
        p = pfolder(r) / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            print(f"{short(r)} profile: training step {s['train']['step_ms']:.1f} ms, one source {s['infer']['step_ms']:.2f} ms")
        for f in sizes:
            p = folder(r, f) / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text())
                print(f"{short(r)} x {f:g}: median {m['median']:.2f} m, {m['params'] / 1e6:.2f} M parameters "
                      f"(+{m['params_calib'] / 1e3:.1f} k calibration), {m['flops_max'] / 1e9:.2f} GFLOP")
    if bad:
        raise SystemExit("some networks failed (the largest ones may not fit in the GPU): the same command tries them again")


if __name__ == "__main__":
    main()

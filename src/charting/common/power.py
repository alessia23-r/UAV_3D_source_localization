"""
Sources at different transmit powers: does a network trained at one power localize sources at another one, and what
helps? Quick study on one scenario and one network (the default config of the tuning, no tuning), on the val sources
(the test sources are never used here). Notebook of the trial with the default config:
notebooks/preliminary/preliminary_power.ipynb (run with --root old/preliminary/results/power); the definitive study,
with the model chosen after the tuning, will get its own notebook.

Received files of the other powers first (the ray tracing does not change: the source transmits at another power, the
noise of the receiver is the same), for every power in SWEEP (slurm/power.sh does all of this):
    python -m src.receiver.make_received plain_lawn --p-tx 10 --workers 8
    python -m src.music.run plain_lawn --set val --p-tx 10 --workers 8         (MUSIC4 at the same powers)
then
    python -m src.charting.common.power --scenario plain_lawn --pipeline feat --head gru [--steps 8000]

Phones (3GPP power class 3) transmit at most 23 dBm and the network sets their power down to -40 dBm; 30 dBm is above
a phone, kept as an upper case.
Trained networks (same config, same seed, only the input changes):
    P0, P10, P20, P30   all the train sources at that power
    mix                 every train source at one of these powers, drawn at random (seed 0)
Test conditions, every val source:
    P0 ... P30      at that power (known sources of the calibration too)
    mix             at one of the powers drawn at random (seed 1, not the draw of the training)
Range of the networks in RANGE_NETS (P10, P20): also on every power of SWEEP (steps of 2 to 5 dB).
Ways to localize, in every condition:
    each network alone, calibrated with the known sources at the power of the condition;
    the ensemble of P0 ... P30: every expert calibrated with the known sources transmitting at its own power (the same
    known sources for all, those heard at every power of POWERS), and every source localized by one expert:
    ens_true the expert of the true power of the source, ens_est the expert of the power estimated at the receiver
    from the largest SNR among the usable waypoints of the source (the nearest power class: median of that SNR over
    the train sources of each power).
Memory: every network (its training and all its evaluations) runs in a process of its own (--net), started by main
one after the other, so whatever the GPU keeps from one network is given back when its process ends; inside it the
memory is freed after every evaluation and written to the log (on the spark one process for everything grew to about
100 GB in 14 hours).
Output in results/power/<scenario>/<pipeline>_<head>/ (--root: another folder instead of results/power):
    config.json, train_<net>/ (model.pt, log.txt, info.json), eval_<net>_on_<cond>.npz (ids, e3d, e2d, ez per draw),
    eval_<expert>_ens_on_<cond>.npz (the same, expert calibrated at its own power), eval_ens_true/ens_est_on_<cond>.npz,
    classes.json (SNR medians per class), power_<cond>.npz (ids, true and estimated class), summary.csv
Run the same command again: what is done is not done again.
"""
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.charting.common import train as T
from src.charting.common.data import ROOT, load_received
from src.charting.common.tuning import TUNING, config, memory
from src.common.waypoints import select
from src.metrics.metrics import STATS, loc_stats

POWERS = (0.0, 10.0, 20.0, 30.0)
NETS = tuple(f"P{p:g}" for p in POWERS) + ("mix",)
CONDS = NETS
SWEEP = (0.0, 5.0, 10.0, 14.0, 17.0, 20.0, 23.0, 26.0, 30.0)                 # the range of RANGE_NETS
RANGE_NETS = ("P10", "P20")
EXPERTS = tuple(f"P{p:g}" for p in POWERS)                                # the ensemble
EXTRA = tuple(f"P{p:g}" for p in SWEEP if f"P{p:g}" not in CONDS)
SEED_TRAIN, SEED_TEST = 0, 1


def p_of(name):
    """'P10' -> 10.0, 'mix' -> the list of powers."""
    return list(POWERS) if name == "mix" else float(name[1:])


def data(scenario, cfg, name, seed):
    return T.load(scenario, dict(cfg, p_tx=p_of(name), p_tx_seed=seed))


def max_snr(scenario, keep, name, seed, S):
    """Largest SNR [dB] among the usable kept waypoints of every source (-inf if none), and the power index of each
    source (the same draw as train.load for 'mix')."""
    snr = []
    for p in POWERS:
        r = load_received(scenario, p_tx_dbm=p)
        s = np.where(r["mask"][:, keep], r["snr"][:, keep], -np.inf)
        snr.append(s.max(1))
    snr = np.stack(snr)
    if name == "mix":
        idx = np.random.default_rng(seed).integers(len(POWERS), size=S)
    else:
        idx = np.full(S, POWERS.index(p_of(name)))
    return snr[idx, np.arange(S)], idx


def trained(out, scenario, cfg, name, device):
    """The network trained on the inputs of `name` (trained now if not saved) and its standardisation."""
    d = data(scenario, cfg, name, SEED_TRAIN)
    tc = cfg["train"]
    _, models = T.pipeline_modules(cfg["pipeline"])
    mc = cfg["model"]
    W, D = d["mask"].shape[1], d["X"].shape[2]
    net = models.Net(D, W, mc["row"], mc["head"], mc["size"], mc["odim"], link_head=cfg["loss"]["mv"] > 0, dims=mc.get("dims"))
    f = out / f"train_{name}"
    if (f / "model.pt").exists():
        net.load_state_dict(torch.load(f / "model.pt", map_location=device))
        net = net.to(device)
    else:
        f.mkdir(parents=True, exist_ok=True)
        _, net, info = T.fit(cfg, d["X"], d["mask"], d["pos"], d["split"], T.Log(f / "log.txt"), device, d["cols"],
                             scale=d["scale"])
        torch.save(net.state_dict(), f / "model.pt")
        (f / "info.json").write_text(json.dumps(info, indent=2))
    mu, sd = T.standardise(d["X"], d["mask"], d["split"]["train"], d["cols"], seed=tc["seed"], scale=d["scale"])
    return net, mu, sd


def evaluate(out, scenario, cfg, net_name, net, mu, sd, cond, device):
    """Errors of a network on the val sources of a test condition (saved, read back if there)."""
    f = out / f"eval_{net_name}_on_{cond}.npz"
    if f.exists():
        return dict(np.load(f))
    d = data(scenario, cfg, cond, SEED_TEST)
    Xg = T.inputs(d["X"], d["mask"], mu, sd, device, d["cols"], scale=d["scale"])
    Z = T.chart(net, Xg, torch.from_numpy(d["mask"]).float().to(device))
    _, err = T.evaluate(Z, d["pos"], d["split"], d["mask"], cfg, device)
    np.savez(f, **err)
    del Xg, Z, d
    free(device)
    return err


def heard_everywhere(scenario, cfg):
    """Sources heard (at least one usable kept waypoint) at every power of POWERS: the pool of the known sources of the
    ensemble, so that every expert is calibrated with the same sources."""
    rec = load_received(scenario)
    keep = select(rec["q"], cfg["waypoints"], scenario)
    return np.all([load_received(scenario, p_tx_dbm=p)["mask"][:, keep].any(1) for p in POWERS], axis=0)


def chart_of(scenario, cfg, net, mu, sd, cond, device):
    d = data(scenario, cfg, cond, SEED_TEST)
    Xg = T.inputs(d["X"], d["mask"], mu, sd, device, d["cols"], scale=d["scale"])
    Z = T.chart(net, Xg, torch.from_numpy(d["mask"]).float().to(device))
    del Xg
    free(device)
    return Z, d


def evaluate_expert(out, scenario, cfg, net_name, net, mu, sd, cond, device, common):
    """An expert of the ensemble on the val sources of a condition, calibrated with the known sources (from `common`)
    transmitting at its own power: the chart of the train sources comes from its own power, that of the val sources
    from the condition (saved, read back if there)."""
    f = out / f"eval_{net_name}_ens_on_{cond}.npz"
    if f.exists():
        return dict(np.load(f))
    Zq, d = chart_of(scenario, cfg, net, mu, sd, cond, device)
    Zc, dc = chart_of(scenario, cfg, net, mu, sd, net_name, device) if cond != net_name else (Zq, d)
    tr = d["split"]["train"]
    Z = Zq.copy()
    Z[tr] = Zc[tr]
    heard = d["mask"].any(1).copy()
    heard[tr] = common[tr]
    _, err = T.evaluate(Z, d["pos"], d["split"], heard[:, None], cfg, device)
    np.savez(f, **err)
    del Zq, Zc, d, dc
    free(device)
    return err


def free(device):
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def conds_of(n):
    return CONDS + (EXTRA if n in RANGE_NETS else ())


def done(out, n):
    return all((out / f"eval_{n}_on_{c}.npz").exists() for c in conds_of(n)) and \
        (n not in EXPERTS or all((out / f"eval_{n}_ens_on_{c}.npz").exists() for c in CONDS))


def run_net(out, scenario, cfg, n, device):
    """Training (if not saved) and every evaluation of one network."""
    net, mu, sd = trained(out, scenario, cfg, n, device)
    free(device)
    print(f"{n} trained: {memory()}", flush=True)
    for c in conds_of(n):
        err = evaluate(out, scenario, cfg, n, net, mu, sd, c, device)
        print(f"{n} on {c}: median {stats(err['e3d'])['median']:.2f} m; {memory()}", flush=True)
    if n in EXPERTS:
        common = heard_everywhere(scenario, cfg)
        for c in CONDS:
            err = evaluate_expert(out, scenario, cfg, n, net, mu, sd, c, device, common)
            print(f"{n} as expert (calibrated at its own power) on {c}: median {stats(err['e3d'])['median']:.2f} m; "
                  f"{memory()}", flush=True)
    del net
    free(device)


def stats(e3d):
    """Mean over the draws of the statistics of the 3D error."""
    st = [loc_stats(x) for x in e3d]
    return {k: float(np.mean([s[k] for s in st])) for k in STATS}


def setup(scenario, pipeline, head, steps, root=None):
    cfg = config(json.loads(TUNING.read_text()), scenario, pipeline, head, {})
    if steps:
        cfg["train"]["steps"] = steps
    out = (Path(root) if root else ROOT / "results" / "power") / scenario / f"{pipeline}_{head}"
    out.mkdir(parents=True, exist_ok=True)
    return cfg, out


def main(scenario, pipeline, head, steps=None, device=None, separate=True, root=None):
    """separate: every network in a process of its own (the memory of the GPU is given back after each one); False
    runs them in this process (tests)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg, out = setup(scenario, pipeline, head, steps, root)
    f = out / "config.json"
    rules = dict(cfg, powers=POWERS, nets=NETS, conds=CONDS, sweep=SWEEP, seed_train=SEED_TRAIN, seed_test=SEED_TEST)
    if f.exists() and json.loads(f.read_text()) != json.loads(json.dumps(rules)):
        raise SystemExit(f"{f} has other settings: move the folder away")
    f.write_text(json.dumps(rules, indent=2))

    rec = load_received(scenario)
    keep = select(rec["q"], cfg["waypoints"], scenario)
    S, split = rec["S"], rec["split"]
    snr_tr, _ = zip(*[max_snr(scenario, keep, f"P{p:g}", SEED_TRAIN, S) for p in POWERS])
    med = [float(np.median(s[split["train"]][np.isfinite(s[split["train"]])])) for s in snr_tr]
    (out / "classes.json").write_text(json.dumps(dict(powers=POWERS, median_max_snr_db=med), indent=2))
    print("median of the largest SNR of the train sources: " + ", ".join(f"{p:g} dBm {m:.1f} dB" for p, m in zip(POWERS, med)),
          flush=True)

    for n in NETS:
        if done(out, n):
            print(f"{n}: done", flush=True)
            continue
        if separate:
            cmd = [sys.executable, "-m", "src.charting.common.power", "--scenario", scenario, "--pipeline", pipeline,
                   "--head", head, "--net", n] + (["--steps", str(steps)] if steps else []) + (["--root", str(root)] if root else [])
            subprocess.run(cmd, check=True)
        else:
            run_net(out, scenario, cfg, n, device)
    E = {(n, c): dict(np.load(out / f"eval_{n}_on_{c}.npz")) for n in NETS for c in conds_of(n)}
    rows = []
    for c in CONDS:
        snr, true = max_snr(scenario, keep, c, SEED_TEST, S)
        est = np.abs(snr[:, None] - np.asarray(med)[None]).argmin(1)
        ids = E[("P20", c)]["ids"]
        np.savez(out / f"power_{c}.npz", ids=ids, true=true[ids], est=est[ids], max_snr=snr[ids])
        for way, pick in [("ens_true", true[ids]), ("ens_est", est[ids])]:
            ex = [dict(np.load(out / f"eval_{x}_ens_on_{c}.npz")) for x in EXPERTS]
            assert all(np.array_equal(x["ids"], ids) for x in ex), "the experts must see the same val sources"
            e = {k: np.stack([x[k] for x in ex]) for k in ("e3d", "e2d", "ez")}
            E[(way, c)] = dict(ids=ids, **{k: v[pick, :, np.arange(len(ids))].T for k, v in e.items()})
            np.savez(out / f"eval_{way}_on_{c}.npz", **E[(way, c)])
        for way in list(NETS) + ["ens_true", "ens_est"]:
            r = E[(way, c)]
            rows.append(dict(condition=c, way=way, n=len(r["ids"]), **stats(r["e3d"]),
                             median_2d=float(np.mean(np.median(r["e2d"], axis=1))),
                             median_vert=float(np.mean(np.median(r["ez"], axis=1))),
                             class_accuracy=float((est[ids] == true[ids]).mean()) if way == "ens_est" else np.nan))
    for n, c in [(n, c) for n in RANGE_NETS for c in EXTRA]:
        r = E[(n, c)]
        rows.append(dict(condition=c, way=n, n=len(r["ids"]), **stats(r["e3d"]),
                         median_2d=float(np.mean(np.median(r["e2d"], axis=1))),
                         median_vert=float(np.mean(np.median(r["ez"], axis=1))), class_accuracy=np.nan))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(f"-> {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="plain_lawn")
    ap.add_argument("--pipeline", default="feat", choices=T.PIPELINES)
    ap.add_argument("--head", default="gru")
    ap.add_argument("--steps", type=int, default=None, help="training steps (default: the config, 8000)")
    ap.add_argument("--net", choices=NETS, default=None, help="only this network, in this process (started by main)")
    ap.add_argument("--root", default=None, help="folder of the output instead of results/power (e.g. the preliminary one)")
    a = ap.parse_args()
    if a.net:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cfg, out = setup(a.scenario, a.pipeline, a.head, a.steps, a.root)
        run_net(out, a.scenario, cfg, a.net, dev)
    else:
        main(a.scenario, a.pipeline, a.head, a.steps, root=a.root)

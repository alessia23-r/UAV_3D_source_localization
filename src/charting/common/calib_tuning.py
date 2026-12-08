"""
Choice of the small calibration network (chart -> x, y, z) for a trained model: every combination of
experiments/calibration.json, cross validation on the known sources only (5% of the train sources). The large network is
not trained again, its chart is read from the folder of the run.

    python -m src.charting.common.calib_tuning results/charting/plain_circle/feat/half_array_gru_M_s0      one or more runs
    python -m src.charting.common.calib_tuning --best [--scenario rural_lawn]                 the best trial of every study

The score of a combination is the median 3D error on the known sources left out, mean over the folds and over the draws of
the known sources. The validation sources are used only afterwards, to compare the chosen network with the usual one
(the one of the run, calib.net): difference of the medians with its 95% interval (paired bootstrap).

Output in the folder of the run: calibration.json (scores, choice, metrics on the validation sources) and calibration.npz
(errors of the validation sources with the chosen network, like errors.npz).
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.charting.common.calibrate import NET, calibrate, known_sources
from src.charting.common.data import ROOT, load_received
from src.metrics.metrics import STATS, loc_stats, paired_bootstrap

GRID = ROOT / "experiments" / "calibration.json"


def many_nets(sets, width, lr, wd, stops, seeds, device="cpu"):
    """The same as mini_net for many networks of one width together, much faster than one at a time.
    sets: (known chart, known positions, query chart) of every data set, seeds: one per set; lr, wd: one value per
    combination. Returns {stop: [[predictions of combination c] of set s]} after each number of iterations in stops."""
    S, C, n = len(sets), len(lr), max(len(a) for a, _, _ in sets)
    d = sets[0][0].shape[1]
    A, B, w = torch.zeros(S, n, d), torch.zeros(S, n, 3), torch.zeros(S, n, 1)
    norm, start = [], []
    for s, (zk, pk, _) in enumerate(sets):
        zm, zs, pm, ps = zk.mean(0), zk.std(0) + 1e-6, pk.mean(0), pk.std(0) + 1e-6
        m = len(zk)
        A[s, :m], B[s, :m] = torch.from_numpy((zk - zm) / zs).float(), torch.from_numpy((pk - pm) / ps).float()
        w[s, :m] = 1 / (3 * m)                                        # mean over the sources of the set and x, y, z
        norm.append((zm, zs, pm, ps))
        torch.manual_seed(seeds[s])
        T = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, 3))
        start.append([T[0].weight.T, T[0].bias[None], T[2].weight.T, T[2].bias[None]])
    each = lambda x: x.repeat_interleave(C, 0).to(device)             # noqa: E731, (set, combination) in one dimension
    A, B, w = each(A), each(B), each(w)
    par = [each(torch.stack([t[i].detach() for t in start])).requires_grad_() for i in range(4)]
    lr = torch.tensor(lr, dtype=torch.float32).repeat(S)[:, None, None].to(device)
    wd = torch.tensor(wd, dtype=torch.float32).repeat(S)[:, None, None].to(device)
    net = lambda x, p: torch.relu(x @ p[0] + p[1]) @ p[2] + p[3]      # noqa: E731
    m1, m2, out = [torch.zeros_like(p) for p in par], [torch.zeros_like(p) for p in par], {}
    for it in range(1, max(stops) + 1):
        grad = torch.autograd.grad(((net(A, par) - B).pow(2) * w).sum(), par)
        with torch.no_grad():                                         # Adam, with its own lr and wd for every network
            for p, g, a, b in zip(par, grad, m1, m2):
                g = g + wd * p
                a.mul_(0.9).add_(g, alpha=0.1)
                b.mul_(0.999).addcmul_(g, g, value=0.001)
                p -= lr * (a / (1 - 0.9 ** it)) / ((b / (1 - 0.999 ** it)).sqrt() + 1e-8)
            if it in stops:
                out[it] = []
                for s, (_, _, zq) in enumerate(sets):
                    zm, zs, pm, ps = norm[s]
                    q = torch.from_numpy((zq - zm) / zs).float().to(device)
                    y = net(q[None], [p[s * C:(s + 1) * C] for p in par]).cpu().numpy()
                    out[it].append(y * ps + pm)
    return out


def scores(Z, pos, known, grid, folds, device="cpu"):
    """[(combination, score)]: median 3D error on the known sources left out, mean over folds and draws."""
    sets, held, seeds = [], [], []
    for d, kn in enumerate(known):
        for part in np.array_split(np.random.default_rng(d).permutation(kn), folds):
            rest = np.setdiff1d(kn, part)
            sets.append((Z[rest], pos[rest], Z[part]))
            held.append(part)
            seeds.append(d)
    pairs = list(itertools.product(grid["lr"], grid["wd"]))
    out = []
    for width in grid["width"]:
        P = many_nets(sets, width, [x[0] for x in pairs], [x[1] for x in pairs], grid["iters"], seeds, device)
        for it in grid["iters"]:
            e = np.array([np.median(np.linalg.norm(y - pos[h], axis=2), axis=1) for y, h in zip(P[it], held)])     # (set, pair)
            out += [(dict(width=width, lr=lr, wd=wd, iters=it), float(v)) for (lr, wd), v in zip(pairs, e.mean(0))]
    return sorted(out, key=lambda x: x[1])


def tune(folder, rules, device="cpu"):
    """One run: choice of the small network, then the validation sources."""
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["eval_set"] != "val":
        raise ValueError(f"{folder}: the choice is made on models evaluated on val, not on {cfg['eval_set']}")
    rec, Z, err = load_received(cfg["scenario"]), np.load(folder / "chart.npz")["Z"], np.load(folder / "errors.npz")
    keep = err["keep"] if "keep" in err.files else np.arange(rec["W"])
    pos, has, train, ev = rec["pos"], rec["mask"][:, keep].any(1), rec["split"]["train"], err["ids"]
    frac, draws, t0 = cfg["calib"]["frac"], cfg["calib"]["draws"], time.time()
    table = scores(Z, pos, known_sources(train, has, frac, draws), rules["grid"], rules["folds"], device)
    best, own = table[0][0], dict(NET, **cfg["calib"].get("net", {}))
    res, e3 = {}, {}
    for name, net in (("usual", own), ("chosen", best)):
        P, _ = calibrate(Z, pos, train, has, ev, frac, draws, device, net)
        e3[name] = np.linalg.norm(P - pos[ev][None], axis=2)
        st = [loc_stats(x) for x in e3[name]]
        res[name] = {k: float(np.mean([s[k] for s in st])) for k in STATS}
    diff, ci = paired_bootstrap(e3["chosen"].mean(0), e3["usual"].mean(0))
    usual = next((v for c, v in table if c == own), None)
    (folder / "calibration.json").write_text(json.dumps(dict(
        net=best, cv=table[0][1], cv_usual=usual, val=res["chosen"], val_usual=res["usual"], diff=diff, ci=ci,
        significant=bool(ci[0] > 0 or ci[1] < 0), n_known=int(round(frac * len(train))), table=[dict(c, cv=v) for c, v in table]), indent=2))
    np.savez(folder / "calibration.npz", ids=ev, e3d=e3["chosen"], keep=keep)
    verdict = "no significant difference" if ci[0] <= 0 <= ci[1] else "significantly better" if diff < 0 else "significantly worse"
    print(f"{folder}\n  chosen {best}, cv {table[0][1]:.3f} m" + (f" (usual {usual:.3f})" if usual else "")
          + f"\n  val median {res['chosen']['median']:.3f} m (usual {res['usual']['median']:.3f}), difference {diff:+.3f} "
          f"[{ci[0]:+.3f}, {ci[1]:+.3f}]: {verdict}  [{time.time() - t0:.0f} s]", flush=True)


def best_folders(scenario=None, model=None, root=ROOT / "results" / "optuna"):
    """Folder of the best completed trial of every study (model: only <pipeline>_<head>)."""
    out = []
    for study in sorted(p.parent for p in root.glob("*/*/study.log")):
        if scenario in (None, study.parent.name) and model in (None, study.name):
            m = [(json.loads(f.read_text())["median"], f.parent) for f in study.glob("trial_*/metrics.json")]
            out += [min(m)[1]] if m else []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--best", action="store_true", help="best trial of every study of the tuning")
    ap.add_argument("--scenario", default=None, help="with --best: only this scenario")
    ap.add_argument("--model", default=None, help="with --best: only this model, e.g. feat_gru")
    ap.add_argument("--force", action="store_true", help="also the runs already done")
    a = ap.parse_args()
    rules = {k: v for k, v in json.loads(GRID.read_text()).items() if not k.startswith("_")}
    folders = a.runs + (best_folders(a.scenario, a.model) if a.best else [])
    if not folders:
        raise SystemExit("no run: give the folders, or --best after the tuning")
    for f in folders:
        if (f / "calibration.json").exists() and not a.force:
            print(f"{f}: already done")
        else:
            tune(f, rules, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()

"""
kNN fingerprinting: the classical reference without a network. The fingerprint of a source is the input of a charting
pipeline (csi or feat: the default input of configs/<pipeline>.json, standardised with the train statistics, zero on
the waypoints it does not reach), flattened. A source is localized at the mean position of the k known sources with the
nearest fingerprint (Euclidean distance).

Known sources: a share `frac` of the train sources (FRACS, from 1% to all), the same draws as the calibration of the
charting (calibrate.known_sources, seeds 100 + draw), so kNN at 5% has exactly the known sources of the charting models.
k: fixed, K = 5 for every scene, flight, fingerprint and share. It was chosen on the val sources (15 December 2026): over
all the cases, the k of KS whose median is closest to the best one of each case (9-17% above it on average, 3 equal).
As a reference the k chosen case by case on the val sources (smallest median, mean over the draws, over KS) is kept
too, in the files with "kval".
Test (--test): the database is train + val as for the final models (final.py), the test sources are localized once with
K and once with the k chosen on the val sources.
Centroid: the trivial reference that does not look at the signal, every source placed at the mean position of the
known sources (the same draws). A kNN close to it does not use the information of its fingerprint.

    python -m src.charting.common.knn --scenario plain_lawn --waypoints lawn20x20 --pipeline feat      val: grid of k
    python -m src.charting.common.knn --scene plain                     every flight of the scene, both pipelines
    python -m src.charting.common.knn --scene plain --test              the same on the test sources (after the val)

Output in results/knn/<scenario>/<waypoints>/<pipeline>/: val_grid.csv (share, k, median... over the draws),
choice.json (k chosen on the val sources per share), eval_<set>_f<share>.npz with K and eval_<set>_kval_f<share>.npz
with the chosen k (ids, e3d, e2d, ez per draw, as the errors of a network), metrics_<set>.csv and
metrics_<set>_kval.csv (k, median, p90, p95, rmse, mae per share), eval_<set>_centroid_f<share>.npz and
metrics_<set>_centroid.csv for the centroid; <set> is val or test.
The distances are computed once between all the query sources and all the train sources, on the GPU when there is one.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.charting.common import train
from src.charting.common.calibrate import known_sources
from src.charting.common.data import ROOT
from src.metrics.metrics import STATS, loc_stats

OUT = ROOT / "results" / "knn"
FRACS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)
KS = (1, 2, 3, 5, 8, 13, 20, 30)
K = 5                                                                 # the k of every result (see above)
DRAWS = 3
PIPES = ("csi", "feat")


def config(pipeline, waypoints, eval_set):
    return dict(train.default_config(pipeline), pipeline=pipeline, waypoints=waypoints, eval_set=eval_set)


def known(train_ids, has_input, frac, draws=DRAWS):
    """The known sources of every draw; with all of them (frac 1) every heard train source, the same for every draw."""
    if frac >= 1:
        pool = np.asarray(train_ids)[np.asarray(has_input)[train_ids]]
        return [pool] * draws
    return known_sources(train_ids, has_input, frac, draws)


def distances(d, query, base, device, chunk=1024):
    """Squared Euclidean distance (len(query), len(base)) between the standardised flattened fingerprints, in float32.
    The query fingerprints stay on the device (float16, as the inputs of the networks), the train ones pass by blocks."""
    mu, sd = train.standardise(d["X"], d["mask"], d["split"]["train"], d["cols"], scale=d["scale"])
    Xg = train.inputs(d["X"], d["mask"], mu, sd, device, d["cols"], scale=d["scale"], log=lambda *a: None)

    def rows(ids):
        ids = np.asarray(ids)
        x = Xg[torch.as_tensor(ids, device=Xg.device)] if torch.is_tensor(Xg) else Xg[ids]
        return x.reshape(len(ids), -1).to(device)

    Q = torch.cat([rows(query[i:i + chunk]) for i in range(0, len(query), chunk)])          # float16
    qn = torch.cat([(Q[i:i + chunk].float() ** 2).sum(1) for i in range(0, len(Q), chunk)])
    out = torch.empty((len(query), len(base)), dtype=torch.float32, device=device)
    for j in range(0, len(base), chunk):
        b = rows(base[j:j + chunk]).float()
        bn = (b ** 2).sum(1)
        for i in range(0, len(query), chunk):
            out[i:i + chunk, j:j + chunk] = (qn[i:i + chunk, None] + bn[None] - 2 * Q[i:i + chunk].float() @ b.T).clamp_min(0)
        del b
    del Xg, Q
    return out


def localize(D, base, pos, kn, k):
    """Mean position of the k nearest known sources: D (n_query, len(base)), kn the known ids (a subset of base)."""
    col = torch.as_tensor(np.searchsorted(base, kn), device=D.device)
    k = min(k, len(kn))
    idx = torch.topk(D[:, col], k, dim=1, largest=False).indices.cpu().numpy()
    return pos[np.asarray(kn)[idx]].mean(1)


def errors(P, true):
    diff = P - true[None]
    return np.linalg.norm(diff, axis=2), np.linalg.norm(diff[..., :2], axis=2), np.abs(diff[..., 2])


def run(scenario, waypoints, pipeline, test=False, device=None, out=OUT):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    f = out / scenario / waypoints / pipeline
    f.mkdir(parents=True, exist_ok=True)
    if test and not (f / "choice.json").exists():
        raise SystemExit(f"{f}: run the val sources first (without --test), they choose k")
    d = train.load(scenario, config(pipeline, waypoints, "test" if test else "val"))
    has = d["mask"].any(1)
    split, pos = d["split"], d["pos"]
    q = split["test" if test else "val"]
    q = q[has[q]]
    base = np.sort(np.asarray(split["train"])[has[split["train"]]])
    D = distances(d, q, base, device)
    tag = "test" if test else "val"
    choice = json.loads((f / "choice.json").read_text()) if test else {}
    grid, rows, rows_kval, rows_cen = [], [], [], []
    for frac in FRACS:
        kns = known(split["train"], has, frac)
        kmax = min(len(x) for x in kns)
        ks = sorted({min(K, kmax), choice[f"{frac:g}"]}) if test else sorted({k for k in KS if k <= kmax} | {min(K, kmax)})
        res = {}
        for k in ks:
            e3, e2, ez = errors(np.stack([localize(D, base, pos, kn, k) for kn in kns]), pos[q])
            st = [loc_stats(x) for x in e3]
            r = dict(frac=frac, k=k, known=int(np.mean([len(x) for x in kns])),
                     **{s: float(np.mean([x[s] for x in st])) for s in STATS})
            grid.append(r)
            res[k] = (r, dict(ids=q, e3d=e3, e2d=e2, ez=ez))
        kv = choice[f"{frac:g}"] if test else min(res, key=lambda k: res[k][0]["median"])
        choice[f"{frac:g}"] = kv
        for k, name, out_rows in ((min(K, kmax), "", rows), (kv, "kval_", rows_kval)):
            np.savez(f / f"eval_{tag}_{name}f{frac:g}.npz", **res[k][1])
            out_rows.append(res[k][0])
        e3, e2, ez = errors(np.stack([np.broadcast_to(pos[kn].mean(0), (len(q), 3)) for kn in kns]), pos[q])
        st = [loc_stats(x) for x in e3]
        rows_cen.append(dict(frac=frac, known=res[min(K, kmax)][0]["known"], **{s: float(np.mean([x[s] for x in st])) for s in STATS}))
        np.savez(f / f"eval_{tag}_centroid_f{frac:g}.npz", ids=q, e3d=e3, e2d=e2, ez=ez)
        print(f"{scenario} {waypoints} {pipeline} {tag}: {frac:.0%} known ({res[min(K, kmax)][0]['known']}), "
              f"k {min(K, kmax)}: median {res[min(K, kmax)][0]['median']:.2f} m, p95 {res[min(K, kmax)][0]['p95']:.2f} m  "
              f"(k chosen on val {kv}: {res[kv][0]['median']:.2f} m; centroid {rows_cen[-1]['median']:.2f} m)", flush=True)
    if not test:
        pd.DataFrame(grid).to_csv(f / "val_grid.csv", index=False)
        (f / "choice.json").write_text(json.dumps(choice, indent=2))
    pd.DataFrame(rows).to_csv(f / f"metrics_{tag}.csv", index=False)
    pd.DataFrame(rows_kval).to_csv(f / f"metrics_{tag}_kval.csv", index=False)
    pd.DataFrame(rows_cen).to_csv(f / f"metrics_{tag}_centroid.csv", index=False)
    del D
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("plain", "rural", "urbandlr"), help="every flight of the scene, both pipelines")
    ap.add_argument("--scenario")
    ap.add_argument("--waypoints")
    ap.add_argument("--pipeline", choices=PIPES)
    ap.add_argument("--test", action="store_true", help="the test sources, with K and with the k chosen on the val sources")
    a = ap.parse_args()
    if a.scene:
        from src.charting.common.final import trajectories
        jobs = [(sc, w, p) for sc, w in trajectories(a.scene, "lawn20x20") for p in PIPES]
    elif a.scenario and a.waypoints:
        jobs = [(a.scenario, a.waypoints, p) for p in ([a.pipeline] if a.pipeline else PIPES)]
    else:
        ap.error("--scene, or --scenario with --waypoints")
    for sc, w, p in jobs:
        tag = "test" if a.test else "val"
        if (OUT / sc / w / p / f"metrics_{tag}_centroid.csv").exists():   # written last (before the centroid: redone)
            print(f"{sc} {w} {p} {tag}: done", flush=True)
            continue
        run(sc, w, p, a.test)


if __name__ == "__main__":
    main()

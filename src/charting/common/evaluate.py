"""
Comparison of charting runs with MUSIC4 on the same sources (src/music/run.py, same split and received file).

    python -m src.charting.common.evaluate --scenarios urbansynth_circle [plain_circle ...]
                                           --runs csi/cnn_mlp_M_s0 feat/cnn_mlp_M_s0 [...]
                                           [--set val|test] [--groups] [--out results/tables/<file>.txt]

With two runs or more, every run is also compared with the best one overall (lowest mean rank of the median over
the scenarios, among the runs present in the most scenarios; the same model for every scenario): paired
bootstrap of the median on the sources both localize; "n.s." means not significantly worse than the best.
A run is <pipeline>/<name> (folder in results/charting/<scenario>/). Several seeds:
"csi/base_s0+csi/base_s1+csi/base_s2" averages the error per source over them.
Main table: per scenario and run, median / p90 / p95 / RMSE / MAE 3D, 2D and vertical median, number of sources, and the
paired bootstrap of the median against MUSIC4 on the sources both localize (src/metrics/metrics.py).
--groups adds the LoS groups (how many of the 4 strongest usable waypoints, the MUSIC4 ones, are LoS) and the
number of usable waypoints, with the bootstrap against MUSIC4 in every group with at least 15 sources.
"""
import argparse
from pathlib import Path

import numpy as np

from src.charting.common import data as DATA
from src.metrics.groups import LOS_KEYS, source_groups
from src.metrics.metrics import paired_bootstrap

ROOT = DATA.ROOT
RES = ROOT / "results"


def load_run(scenario, name):
    """{source id: 3D error} averaged over the draws and over the '+' separated runs (common sources)."""
    per, per2, perz = [], [], []
    for r in name.split("+"):
        e = np.load(RES / "charting" / scenario / r / "errors.npz")
        ids = e["ids"].tolist()
        per.append(dict(zip(ids, e["e3d"].mean(0))))
        per2.append(dict(zip(ids, e["e2d"].mean(0))))
        perz.append(dict(zip(ids, e["ez"].mean(0))))
    common = sorted(set.intersection(*[set(p) for p in per]))
    avg = lambda P: {s: float(np.mean([p[s] for p in P])) for s in common}  # noqa: E731
    return avg(per), avg(per2), avg(perz)


def load_music(scenario, which):
    f = RES / "music" / f"{scenario}_{which}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    e = z["est"] - z["true"]
    ok = np.isfinite(e).all(1)
    ids = z["ids"][ok].tolist()
    return (dict(zip(ids, np.linalg.norm(e[ok], axis=1))), dict(zip(ids, np.linalg.norm(e[ok, :2], axis=1))),
            dict(zip(ids, np.abs(e[ok, 2]))), len(z["ids"]))


def verdict(a, b, ss):
    cm = [s for s in ss if s in a and s in b]
    if len(cm) < 15:
        return f"{len(cm)} sources, too few"
    d, ci = paired_bootstrap([a[s] for s in cm], [b[s] for s in cm])
    v = "better" if ci[1] < 0 else "worse" if ci[0] > 0 else "n.s."
    return f"{d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] {v} ({len(cm)})"


def stats(d, ss=None):
    e = np.array([d[s] for s in (d if ss is None else ss) if s in d])
    if len(e) == 0:
        return "     -      -      -      -      -"
    return f"{np.median(e):6.2f} {np.percentile(e, 90):6.2f} {np.percentile(e, 95):6.2f} {np.sqrt(np.mean(e ** 2)):6.2f} {e.mean():6.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--set", default="val", choices=["val", "test"])
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lines = []
    out = lambda s="": (print(s, flush=True), lines.append(s))              # noqa: E731

    best_all, ranks = None, {}
    if len(a.runs) >= 2:
        for sc in a.scenarios:
            med = {r: np.median(list(load_run(sc, r)[0].values())) for r in a.runs
                   if all((RES / "charting" / sc / x / "errors.npz").exists() for x in r.split("+"))}
            for k, r in enumerate(sorted(med, key=med.get), 1):
                ranks.setdefault(r, []).append(k)
        if ranks:
            top = max(len(v) for v in ranks.values())
            best_all = min((r for r in ranks if len(ranks[r]) == top), key=lambda r: np.mean(ranks[r]))

    for sc in a.scenarios:
        mus = load_music(sc, a.set)
        runs = {}
        for r in a.runs:
            if all((RES / "charting" / sc / x / "errors.npz").exists() for x in r.split("+")):
                runs[r] = load_run(sc, r)
        out(f"\n{'=' * 110}\n{sc} ({a.set})" + ("" if mus else "  -- MUSIC4 missing: python -m src.music.run " + sc
                                                 + " --set " + a.set))
        out(f"  {'model':<28}{'n':>6}  {'med':>6} {'p90':>6} {'p95':>6} {'RMSE':>6} {'MAE':>6}  {'2D':>6} {'vert':>6}   model - MUSIC4")
        for r, (e3, e2, ez) in runs.items():
            v = verdict(e3, mus[0], list(e3)) if mus else ""
            out(f"  {r[:28]:<28}{len(e3):>6}  {stats(e3)}  {np.median(list(e2.values())):6.2f} "
                f"{np.median(list(ez.values())):6.2f}   {v}")
        if mus:
            out(f"  {'MUSIC4':<28}{len(mus[0]):>6}  {stats(mus[0])}  {np.median(list(mus[1].values())):6.2f} "
                f"{np.median(list(mus[2].values())):6.2f}   localized {len(mus[0])} of {mus[3]}")

        if best_all in runs and len(runs) >= 2:
            best = best_all
            out(f"\n  against the best model overall ({best}, mean rank {np.mean(ranks[best]):.1f} over "
                f"{len(ranks[best])} scenarios): model - best")
            for r, (e3, _, _) in runs.items():
                if r != best:
                    out(f"  {r[:28]:<28}  {verdict(e3, runs[best][0], list(e3))}")

        if a.groups and runs:
            G = source_groups(sc, a.set)
            grp = dict(zip(G["ids"].tolist(), G["los4"])); ubin = dict(zip(G["ids"].tolist(), G["usable_bin"]))
            ev = G["ids"].tolist()
            tables = [("LoS links among the 4 strongest usable waypoints", LOS_KEYS, lambda s, k: grp[s] == k),
                      ("usable waypoints", G["bin_keys"], lambda s, k: ubin[s] == k)]
            for title, keys, member in tables:
                out(f"\n  {sc}, median 3D [m] (n): {title}")
                names = list(runs) + (["MUSIC4"] if mus else [])
                out("  " + f"{'group':<8}{'n':>6}" + "".join(f"{n[:18]:>20}" for n in names))
                for k in keys:
                    ss = [s for s in ev if member(s, k)]
                    row = f"  {k:<8}{len(ss):>6}"
                    for d in [runs[r][0] for r in runs] + ([mus[0]] if mus else []):
                        e = [d[s] for s in ss if s in d]
                        row += f"{(f'{np.median(e):.2f} ({len(e)})' if e else '-'):>20}"
                    out(row)
                    if mus:
                        for r in runs:
                            out(f"  {'':<14}{r[:24]} - MUSIC4: {verdict(runs[r][0], mus[0], ss)}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

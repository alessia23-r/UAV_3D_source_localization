"""
Builds notebooks/preliminary/preliminary_power.ipynb (run from the repo root: python notebooks/make/make_preliminary_power.py).
The trial run of the power study on the spark (14 December 2026, default config, before the tuning), kept as a
preliminary: results in old/preliminary/results/power/, figures in old/preliminary/results/report/power/. The
definitive study (tuned model, on CARA) is notebooks/power_test.ipynb from make_power.py.
Edit the cells here, not in the notebook: the notebook is rewritten every time. One figure per cell.
"""
import json
from pathlib import Path


def when(cond, missing, code):
    """A cell that says what is missing instead of failing."""
    body = "\n".join("    " + x if x else x for x in code.strip("\n").split("\n"))
    return f"if not ({cond}):\n    print({missing!r})\nelse:\n{body}"


CELLS = [
    ("md", r"""
# Preliminary: sources at different transmit powers
**Preliminary trial** (spark, 14 December 2026): the network has the default config, not the tuned one. The definitive
study is `notebooks/power_test.ipynb`, with the model chosen after the tuning.

Does a network trained with every source at 20 dBm localize sources that transmit at another power, and what helps?
A quick study before the tuning: one scenario (`SCENARIO`, flight `lawn20x20` at 20 m), one network with the default
config of the tuning (`PIPELINE`, `HEAD`, no tuning), the val sources only (the test sources are never used here).
The ray tracing is the same at every power: only the noise of the receiver changes, so a lower power means a lower SNR
on every link and fewer usable waypoints (SNR above eta).

Phones (3GPP power class 3) transmit at most 23 dBm, and the network lowers their power down to -40 dBm when they are
near their base station; 30 dBm is above a phone and is kept as an upper case.

Networks (same config and seed, only the input of the training changes):
- `P0`, `P10`, `P20`, `P30`: every train source at that power;
- `mix`: every train source at 0, 10, 20 or 30 dBm drawn at random.

Test conditions, every val source and the known sources of the calibration: `P0` ... `P30` at that power, and `mix` at
a power drawn at random (another draw than the training). In every condition:
- every network alone;
- `ens_true`: the network of the true power of the source (the best an ensemble can do);
- `ens_est`: the network of the power estimated at the receiver: the largest SNR among the usable waypoints of the
  source, put in the power class whose median of that SNR over the train sources is nearest;
- MUSIC4 at the same power, as a reference.

Section 5: the range of powers that the network trained at 20 dBm covers well, from a finer sweep of test powers.

To reproduce (everything is saved; a second run only reads): `sbatch slurm/power.sh plain_lawn` on CARA, or by hand
the received files and MUSIC4 at every power of `SWEEP` in src/charting/common/power.py, then

    python -m src.charting.common.power --scenario plain_lawn --pipeline feat --head gru

Output of the study in `results/power/<scenario>/<pipeline>_<head>/` (src/charting/common/power.py); figures and
tables of this notebook in `results/report/power/`.

The error of a source is the mean of its 3D error over the draws of the known sources. Intervals: 95% bootstrap of the
median; `vs P20`: median of a way minus median of the network trained at 20 dBm on the same sources, paired bootstrap,
**yes** where the interval does not contain 0.
"""),
    ("code", r"""
import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "src").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from src.metrics.metrics import bootstrap_median_ci, paired_bootstrap

SCENARIO, PIPELINE, HEAD = "plain_lawn", "feat", "gru"
from src.charting.common.power import POWERS, SWEEP
POWERS, SWEEP = [int(p) for p in POWERS], [int(p) for p in SWEEP]
CONDS = [f"P{p}" for p in POWERS] + ["mix"]
WAYS = CONDS + ["ens_true", "ens_est"]
MARGIN = 0.10          # section 5: acceptable, at most 10% above the median of the network at 20 dBm on its own sources
IN = ROOT / "old" / "preliminary" / "results" / "power" / SCENARIO / f"{PIPELINE}_{HEAD}"
MDIR = ROOT / "results" / "music"
OUT = ROOT / "old" / "preliminary" / "results" / "report" / "power"
OUT.mkdir(parents=True, exist_ok=True)
READY = (IN / "summary.csv").exists()
print(f"{IN}: {'ready' if READY else 'not there yet, run src.charting.common.power first'}")


def errors(way, cond):
    # error of every val source (mean over the draws), indexed by source
    z = np.load(IN / f"eval_{way}_on_{cond}.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


def music(cond):
    # MUSIC4 error of the val sources in a condition (NaN: not localized); mix: each source at its drawn power
    def one(p):
        f = MDIR / f"{SCENARIO}{'' if p == 20 else f'_P{p}'}_val.npz"
        if not f.exists():
            return None
        z = np.load(f)
        return pd.Series(np.linalg.norm(z["est"] - z["true"], axis=1), index=z["ids"])
    if cond != "mix":
        return one(int(cond[1:]))
    parts = [one(p) for p in POWERS]
    if any(s is None for s in parts):
        return None
    z = np.load(IN / "power_mix.npz")
    true = pd.Series(z["true"], index=z["ids"])
    ids = parts[0].index.intersection(true.index)
    return pd.Series([parts[true[i]][i] for i in ids], index=ids)
"""),
    ("md", r"""
## 1. Power classes at the receiver
The largest SNR among the usable waypoints of a source, for the val sources at each power, and the classes used by
`ens_est` (vertical lines: the medians over the train sources). Table: how often `ens_est` picks the true power.
"""),
    ("code", when("READY", "no study yet", r"""
med = json.loads((IN / "classes.json").read_text())["median_max_snr_db"]
fig, ax = plt.subplots(figsize=(7, 3.8))
for k, p in enumerate(POWERS):
    z = np.load(IN / f"power_P{p}.npz")
    s = z["max_snr"][np.isfinite(z["max_snr"])]
    ax.hist(s, bins=60, histtype="step", lw=1.5, color=f"C{k}", label=f"{p} dBm")
    ax.axvline(med[k], color=f"C{k}", ls="--", lw=1)
ax.set(xlabel="largest SNR among the usable waypoints [dB]", ylabel="val sources")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); fig.savefig(OUT / "max_snr.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
rows = []
for c in CONDS:
    z = np.load(IN / f"power_{c}.npz")
    rows.append(dict(condition=c, sources=len(z["ids"]), correct=(z["est"] == z["true"]).mean()))
display(pd.DataFrame(rows).style.format({"correct": "{:.1%}"}).hide(axis="index"))
z = np.load(IN / "power_mix.npz")
print("condition mix, rows true power, columns estimated:")
display(pd.crosstab(pd.Series(np.array(POWERS)[z["true"]], name="true"), pd.Series(np.array(POWERS)[z["est"]], name="estimated")))
""")),
    ("md", r"""
## 2. Every way in every condition
Median 3D error with its interval, the other statistics and the paired comparison with the network trained at 20 dBm.
MUSIC4: median of the localized sources only, and the share it localizes (the networks give a position to every source
with at least one usable waypoint), so its median is not paired with the others.
"""),
    ("code", when("READY", "no study yet", r"""
S = pd.read_csv(IN / "summary.csv")
rows = []
for c in CONDS:
    ref = errors("P20", c)
    for w in WAYS:
        e = errors(w, c)
        lo, hi = bootstrap_median_ci(e.values)
        r = dict(condition=c, way=w, sources=len(e), median=np.median(e), ci=f"[{lo:.2f}, {hi:.2f}]",
                 **S[(S.condition == c) & (S.way == w)][["p90", "p95", "rmse", "mae", "median_2d", "median_vert"]].iloc[0].to_dict())
        if w != "P20":
            dm, (a, b) = paired_bootstrap(e[ref.index].values, ref.values)
            r.update({"vs P20 [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "significant": "yes" if a > 0 or b < 0 else "no"})
        rows.append(r)
    m = music(c)
    if m is not None:
        loc = m.dropna()
        lo, hi = bootstrap_median_ci(loc.values)
        rows.append(dict(condition=c, way="MUSIC4", sources=len(m), median=np.median(loc), ci=f"[{lo:.2f}, {hi:.2f}]",
                         localized=len(loc) / len(m)))
T = pd.DataFrame(rows)
T.to_csv(OUT / "power.csv", index=False)
for c in CONDS:
    print(f"condition {c}")
    display(T[T.condition == c].drop(columns="condition").style.format(precision=2, na_rep="").format(
        {"localized": "{:.1%}"}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 3. Median against the test condition
One line per way (MUSIC4 dashed, localized sources only), with the 95% intervals of the medians.
"""),
    ("code", when("READY", "no study yet", r"""
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(CONDS))
for k, w in enumerate(WAYS + ["MUSIC4"]):
    t = T[T.way == w].set_index("condition").reindex(CONDS)
    ci = np.array([[float(v) for v in s.strip("[]").split(",")] if isinstance(s, str) else [np.nan, np.nan] for s in t["ci"]])
    dx = (k - len(WAYS) / 2) * 0.05
    ax.errorbar(x + dx, t["median"], yerr=[t["median"] - ci[:, 0], ci[:, 1] - t["median"]], fmt="--s" if w == "MUSIC4" else "-o",
                ms=4, capsize=2, color="0.3" if w == "MUSIC4" else f"C{k}", label=w)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n({'random power' if c == 'mix' else c[1:] + ' dBm'})" for c in CONDS])
ax.set(ylabel="median 3D error [m]", xlabel="power of the val sources", title=f"{SCENARIO}, {PIPELINE} {HEAD}, lawn20x20")
ax.set_ylim(bottom=0); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); fig.savefig(OUT / "power.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
## 4. Verdicts
For every condition: the best way (lowest median) and, for `mix`, `ens_true` and `ens_est`, whether they beat the
network trained at 20 dBm.
"""),
    ("code", when("READY", "no study yet", r"""
for c in CONDS:
    t = T[(T.condition == c) & (T.way != "MUSIC4")]
    best = t.loc[t["median"].idxmin()]
    print(f"{c}: best {best.way} ({best['median']:.2f} m)")
    for w in ["mix", "ens_true", "ens_est"]:
        r = t[t.way == w].iloc[0]
        verdict = ("better than P20" if r["vs P20 [m]"].startswith("-") else "worse than P20") if r["significant"] == "yes" else "no significant difference from P20"
        print(f"    {w}: {r['vs P20 [m]']} m, {verdict}")
""")),
    ("md", r"""
## 5. Range covered by the network trained at 20 dBm
The network `P20` on the val sources at every power of `SWEEP`, with MUSIC4 at the same powers (localized sources only).
A power is **covered** when the network is not worse than at 20 dBm by more than `MARGIN` (10%) of its median at
20 dBm: paired bootstrap of the difference of the medians on the same sources, the upper end of the 95% interval
below the margin (a test of non-inferiority). The covered range is the stretch of covered powers around 20 dBm, as
fine as the steps of `SWEEP`. Change `MARGIN` in the first cell for another tolerance.
"""),
    ("code", when("READY", "no study yet", r"""
ref = errors("P20", "P20")
m20 = np.median(ref)
rows = []
for p in SWEEP:
    c = f"P{p}"
    if not (IN / f"eval_P20_on_{c}.npz").exists():
        continue
    e = errors("P20", c)
    lo, hi = bootstrap_median_ci(e.values)
    both = e.index.intersection(ref.index)
    dm, (a, b) = paired_bootstrap(e[both].values, ref[both].values)
    mu = music(c)
    rows.append(dict(power=p, sources=len(e), median=np.median(e), lo=lo, hi=hi, diff=dm, diff_hi=b,
                     covered=bool(b < MARGIN * m20),
                     music_median=np.median(mu.dropna()) if mu is not None else np.nan,
                     music_localized=mu.notna().mean() if mu is not None else np.nan))
R = pd.DataFrame(rows)
R.to_csv(OUT / "range_P20.csv", index=False)
ok = R.set_index("power")["covered"]
i = SWEEP.index(20)
low = high = 20
for p in reversed(SWEEP[:i]):
    if p in ok and ok[p]: low = p
    else: break
for p in SWEEP[i + 1:]:
    if p in ok and ok[p]: high = p
    else: break
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.axvspan(low - 0.5, high + 0.5, color="C2", alpha=0.12, label=f"covered: {low} to {high} dBm")
ax.axhline(m20 * (1 + MARGIN), color="C2", ls=":", lw=1, label=f"median at 20 dBm + {MARGIN:.0%}")
ax.errorbar(R["power"], R["median"], yerr=[R["median"] - R["lo"], R["hi"] - R["median"]], fmt="-o", ms=4, capsize=3,
            color="C1", label="network trained at 20 dBm")
ax.plot(R["power"], R["music_median"], "--s", ms=4, color="0.3", label="MUSIC4 (localized sources)")
ax.axvline(23, color="0.5", lw=0.8, ls="--"); ax.text(23, ax.get_ylim()[1], " phone max", va="top", fontsize=8, color="0.4")
ax.set(xlabel="transmit power of the val sources [dBm]", ylabel="median 3D error [m]", title=f"{SCENARIO}, {PIPELINE} {HEAD}, lawn20x20")
ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(OUT / "range_P20.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
display(R.style.format({"median": "{:.2f}", "lo": "{:.2f}", "hi": "{:.2f}", "diff": "{:+.2f}", "diff_hi": "{:+.2f}",
                        "music_median": "{:.2f}", "music_localized": "{:.1%}"}).hide(axis="index"))
print(f"the network trained at 20 dBm covers {low} to {high} dBm (at most {MARGIN:.0%} above its {m20:.2f} m at 20 dBm, "
      f"steps of SWEEP: {SWEEP})")
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("preliminary", "preliminary_power.ipynb").write_text(json.dumps(nb, indent=1))
print(f"preliminary_power written, {len(CELLS)} cells")

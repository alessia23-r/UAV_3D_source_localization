"""
Builds notebooks/preliminary/preliminary_power.ipynb (run from the repo root: python notebooks/make/make_preliminary_power.py).
The trial of the power study (default config, before the tuning), kept as a preliminary: results in
old/preliminary/results/power/, figures and tables in old/preliminary/results/report/power/. The definitive study, with
the model chosen after the tuning, will get its own notebook later.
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
**Preliminary trial**: one network with the default config of the tuning (not tuned), one scenario (`plain_lawn`,
flight `lawn20x20` at 20 m), the val sources only (the test sources are never used). The definitive study will be done
again with the model chosen after the tuning.

**Question.** The networks are trained with every source at 20 dBm. Real sources transmit at other powers: phones
(3GPP power class 3) at most 23 dBm, and the network lowers them down to -40 dBm near their base station; 30 dBm is
above a phone and is kept as an upper case. Does a network trained at one power localize sources at another one, and
what helps? The ray tracing is the same at every power: only the noise of the receiver counts, so a lower power means
a lower SNR on every link and fewer usable waypoints (SNR above eta).

**Networks** (same config and seed, only the input of the training changes):
- `P0`, `P10`, `P20`, `P30`: every train source at that power;
- `mix` (the multi-power network): every train source at 0, 10, 20 or 30 dBm, drawn at random.

**Test conditions** (every val source): `P0` ... `P30` all at that power; `mix` (sources at random powers) each at a
power drawn at random among the four (another draw than the training). `mix` is thus both a network and a test
condition: the text says which one. The known sources (5% of the train sources) give the calibration of the chart; a network alone is
calibrated with the known sources at the power of the condition.

**Ensemble of P0 ... P30** (the experts): every expert is calibrated with the same known sources transmitting at its
own power (P0 with the known sources at 0 dBm, P10 at 10 dBm, ...), and every source is localized by one expert:
- `ens_true`: the expert of the true power of the source (the best an ensemble can do);
- `ens_est`: the expert of the power estimated at the receiver (largest SNR among the usable waypoints of the source,
  nearest class: median of that SNR over the train sources of each power).

**Sections**
1. Power classes at the receiver: can the drone tell the power of a source?
2. Train at one power, test at another: the matrix of the four networks.
3. Range of the network trained at 20 dBm.
4. Range of the network trained at 10 dBm.
5. The ensemble at fixed powers.
6. Sources at random powers: the mix network, the ensemble and the single networks.
7. Summary.

**Statistics.** The error of a source is the mean of its 3D error over the draws of the known sources. Intervals: 95%
bootstrap of the median. A comparison between two ways is a paired bootstrap of the difference of the medians on the
same sources: **significant** when its interval does not contain 0. MUSIC4 gives a position only to the sources it can
localize: its statistics are over those sources, and in section 6 it is paired with the networks on those sources.

To reproduce: `sbatch slurm/power.sh plain_lawn` (the received files and MUSIC4 at every power of `SWEEP`), then
`python -m src.charting.common.power --scenario plain_lawn --pipeline feat --head gru --root old/preliminary/results/power`.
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
from src.charting.common.power import POWERS, SWEEP, RANGE_NETS
POWERS, SWEEP = [int(p) for p in POWERS], [int(p) for p in SWEEP]
NETS = [f"P{p}" for p in POWERS]
CONDS = NETS + ["mix"]
MARGIN = 0.10          # sections 3 and 4: covered when at most 10% above the median of the network at its own power
IN = ROOT / "old" / "preliminary" / "results" / "power" / SCENARIO / f"{PIPELINE}_{HEAD}"
MDIR = ROOT / "results" / "music"
OUT = ROOT / "old" / "preliminary" / "results" / "report" / "power"
OUT.mkdir(parents=True, exist_ok=True)
READY = (IN / "summary.csv").exists() and (IN / "eval_P10_on_P5.npz").exists() and (IN / "eval_P0_ens_on_mix.npz").exists()
print(f"{IN}: {'ready' if READY else 'not complete, run src.charting.common.power again'}")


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


def med_ci(e):
    lo, hi = bootstrap_median_ci(e.values)
    return np.median(e), lo, hi


def versus(e, ref):
    # paired difference of the medians (e minus ref) on the common sources, interval and verdict
    both = e.index.intersection(ref.index)
    dm, (a, b) = paired_bootstrap(e[both].values, ref[both].values)
    verdict = "no significant difference" if a <= 0 <= b else ("significantly better" if b < 0 else "significantly worse")
    return dm, a, b, verdict
"""),
    ("md", r"""
## 1. Power classes at the receiver
**What it shows.** For the val sources at each transmit power, the histogram of the largest SNR among the usable
waypoints of the source. The dashed vertical lines are the medians over the train sources: `ens_est` gives a source the
class whose median is nearest to its SNR.

**How to read it.** Well separated histograms mean that the drone can tell the power of a source from what it
receives, so `ens_est` picks the right expert.
"""),
    ("code", when("READY", "no study yet", r"""
med = json.loads((IN / "classes.json").read_text())["median_max_snr_db"]
fig, ax = plt.subplots(figsize=(7, 3.8))
for k, p in enumerate(POWERS):
    z = np.load(IN / f"power_P{p}.npz")
    s = z["max_snr"][np.isfinite(z["max_snr"])]
    ax.hist(s, bins=60, histtype="step", lw=1.5, color=f"C{k}", label=f"{p} dBm")
    ax.axvline(med[k], color=f"C{k}", ls="--", lw=1)
ax.set(xlabel="largest SNR among the usable waypoints [dB]", ylabel="val sources", title="largest SNR of a source, per transmit power")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); fig.savefig(OUT / "1_max_snr.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
**Table.** The share of val sources that `ens_est` puts in the right class, per condition, and for `mix` the matrix
true power against estimated power.
"""),
    ("code", when("READY", "no study yet", r"""
rows = []
for c in CONDS:
    z = np.load(IN / f"power_{c}.npz")
    rows.append(dict(condition=c, sources=len(z["ids"]), right_class=(z["est"] == z["true"]).mean()))
display(pd.DataFrame(rows).style.format({"right_class": "{:.1%}"}).hide(axis="index"))
z = np.load(IN / "power_mix.npz")
print("condition mix, rows true power [dBm], columns estimated power [dBm]:")
display(pd.crosstab(pd.Series(np.array(POWERS)[z["true"]], name="true"), pd.Series(np.array(POWERS)[z["est"]], name="estimated")))
""")),
    ("md", r"""
## 2. Train at one power, test at another
**What it shows.** Median 3D error of each network (rows: the power of the training) on the val sources at each power
(columns: the power of the test). The diagonal is a network on its own power. Every network alone is calibrated with
the known sources at the power of the test.

**How to read it.** Along a column, the lowest value is the best network for sources at that power. Along a row, how
fast a network degrades away from its own power: to the left (weaker sources than in the training) and to the right
(stronger ones).
"""),
    ("code", when("READY", "no study yet", r"""
M = pd.DataFrame([[np.median(errors(n, c)) for c in NETS] for n in NETS], index=[f"trained {n}" for n in NETS],
                 columns=[f"test {c}" for c in NETS])
fig, ax = plt.subplots(figsize=(6.2, 4.8))
im = ax.imshow(M.values, cmap="viridis_r")
for i in range(len(NETS)):
    for j in range(len(NETS)):
        ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=10,
                color="white" if M.values[i, j] > np.median(M.values) else "black", fontweight="bold" if i == j else None)
ax.set_xticks(range(len(NETS))); ax.set_xticklabels([f"{p} dBm" for p in POWERS])
ax.set_yticks(range(len(NETS))); ax.set_yticklabels([f"{p} dBm" for p in POWERS])
ax.set(xlabel="power of the test sources", ylabel="power of the training", title="median 3D error [m]")
fig.colorbar(im, ax=ax, label="median 3D error [m]")
plt.tight_layout(); fig.savefig(OUT / "2_cross_matrix.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
M.to_csv(OUT / "2_cross_matrix.csv")
""")),
    ("md", r"""
**Table and verdicts.** For every test power: each network against the network trained at that same power (the
diagonal), paired on the same sources.
"""),
    ("code", when("READY", "no study yet", r"""
rows = []
for c in NETS:
    ref = errors(c, c)
    for n in NETS:
        m, lo, hi = med_ci(errors(n, c))
        r = dict(test=c, trained=n, median=m, ci=f"[{lo:.2f}, {hi:.2f}]")
        if n != c:
            dm, a, b, v = versus(errors(n, c), ref)
            r.update({"vs own power [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "verdict": v})
        rows.append(r)
X = pd.DataFrame(rows)
X.to_csv(OUT / "2_cross_table.csv", index=False)
display(X.style.format({"median": "{:.2f}"}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 3. Range of the network trained at 20 dBm
**What it shows.** The network `P20` on the val sources at every power of `SWEEP` (steps of 3 to 5 dB), with its 95%
intervals, and MUSIC4 at the same powers (dashed, localized sources only). The green band is the covered range.

**Rule.** A power is **covered** when the network there is not worse than at its own power by more than `MARGIN` (10%)
of its median at its own power: paired bootstrap of the difference on the same sources, upper end of the 95% interval
below the margin (a test of non-inferiority). The range is the stretch of covered powers around the training power.
"""),
    ("code", when("READY", "no study yet", r"""
def coverage(net):
    # range of the network net over SWEEP: figure, table and the covered stretch around its own power
    p0 = int(net[1:])
    ref = errors(net, net)
    m0 = np.median(ref)
    rows = []
    for p in SWEEP:
        c = f"P{p}"
        if not (IN / f"eval_{net}_on_{c}.npz").exists():
            continue
        e = errors(net, c)
        m, lo, hi = med_ci(e)
        dm, a, b, _ = versus(e, ref)
        mu = music(c)
        rows.append(dict(power=p, sources=len(e), median=m, lo=lo, hi=hi, diff=dm, diff_hi=b, covered=bool(b < MARGIN * m0),
                         music_median=np.median(mu.dropna()) if mu is not None else np.nan,
                         music_localized=mu.notna().mean() if mu is not None else np.nan))
    R = pd.DataFrame(rows)
    ok = R.set_index("power")["covered"]
    i = SWEEP.index(p0)
    low = high = p0
    for p in reversed(SWEEP[:i]):
        if p in ok and ok[p]: low = p
        else: break
    for p in SWEEP[i + 1:]:
        if p in ok and ok[p]: high = p
        else: break
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvspan(low - 0.5, high + 0.5, color="C2", alpha=0.12, label=f"covered: {low} to {high} dBm")
    ax.axhline(m0 * (1 + MARGIN), color="C2", ls=":", lw=1, label=f"median at {p0} dBm + {MARGIN:.0%}")
    ax.errorbar(R["power"], R["median"], yerr=[R["median"] - R["lo"], R["hi"] - R["median"]], fmt="-o", ms=4, capsize=3,
                color="C1", label=f"network trained at {p0} dBm")
    ax.plot(R["power"], R["music_median"], "--s", ms=4, color="0.3", label="MUSIC4 (localized sources)")
    ax.axvline(23, color="0.5", lw=0.8, ls="--"); ax.text(23, ax.get_ylim()[1], " phone max", va="top", fontsize=8, color="0.4")
    ax.set(xlabel="transmit power of the val sources [dBm]", ylabel="median 3D error [m]",
           title=f"range of the network trained at {p0} dBm")
    ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(); fig.savefig(OUT / f"{3 if net == 'P20' else 4}_range_{net}.png", dpi=150, facecolor="white",
                                    bbox_inches="tight"); plt.show()
    R.to_csv(OUT / f"{3 if net == 'P20' else 4}_range_{net}.csv", index=False)
    return R, low, high, m0


R20, low20, high20, m20 = coverage("P20")
""")),
    ("md", r"""
**Table.** Median and interval at every power, the paired difference from the median at 20 dBm (`diff`, upper end
`diff_hi`), whether the power is covered, and MUSIC4 (median of the localized sources and the share it localizes).
"""),
    ("code", when("READY", "no study yet", r"""
display(R20.style.format({"median": "{:.2f}", "lo": "{:.2f}", "hi": "{:.2f}", "diff": "{:+.2f}", "diff_hi": "{:+.2f}",
                          "music_median": "{:.2f}", "music_localized": "{:.1%}"}).hide(axis="index"))
print(f"the network trained at 20 dBm covers {low20} to {high20} dBm (at most {MARGIN:.0%} above its {m20:.2f} m at 20 dBm)")
""")),
    ("md", r"""
## 4. Range of the network trained at 10 dBm
**What it shows.** The same as section 3 for the network `P10`: does a network trained with weaker sources cover a
wider range of powers? Same rule, with its own median at 10 dBm as the reference.
"""),
    ("code", when("READY", "no study yet", r"""
R10, low10, high10, m10 = coverage("P10")
""")),
    ("md", r"""
**Table.** As in section 3, for the network trained at 10 dBm.
"""),
    ("code", when("READY", "no study yet", r"""
display(R10.style.format({"median": "{:.2f}", "lo": "{:.2f}", "hi": "{:.2f}", "diff": "{:+.2f}", "diff_hi": "{:+.2f}",
                          "music_median": "{:.2f}", "music_localized": "{:.1%}"}).hide(axis="index"))
print(f"the network trained at 10 dBm covers {low10} to {high10} dBm (at most {MARGIN:.0%} above its {m10:.2f} m at 10 dBm)")
""")),
    ("md", r"""
## 5. The ensemble at fixed powers
**What it shows.** For the val sources at each power (all at 0, then all at 10, 20 and 30 dBm): the median 3D error of
`ens_est` (every source localized by the expert of its estimated power), of the networks trained at one power only,
20 dBm (`P20`, what we use today) and 10 dBm (`P10`), and of MUSIC4 (dashed, localized sources only), with the 95%
intervals of the median.

**How to read it.** Where `ens_est` is below `P20` and `P10` the ensemble gains over a single network trained at one
power; where the lines meet a single network is already enough at that power. `ens_true` (the expert of the true
power) is in the table only: at a fixed power it gives the same numbers as `ens_est` up to the sources whose class is
estimated wrong (section 1).
"""),
    ("code", when("READY", "no study yet", r"""
fig, ax = plt.subplots(figsize=(8, 4.4))
x = np.arange(len(NETS))
for k, (w, col, lab) in enumerate([("ens_est", "C6", "ens_est (expert of the estimated power)"),
                                   ("P20", "C2", "network trained at 20 dBm"), ("P10", "C1", "network trained at 10 dBm")]):
    m, lo, hi = map(np.array, zip(*[med_ci(errors(w, c)) for c in NETS]))
    ax.errorbar(x + (k - 1) * 0.08, m, yerr=[m - lo, hi - m], fmt="-o", ms=4, capsize=3, color=col, label=lab)
mus = [music(c) for c in NETS]
if all(mu is not None for mu in mus):
    m, lo, hi = map(np.array, zip(*[med_ci(mu.dropna()) for mu in mus]))
    ax.errorbar(x + 0.24, m, yerr=[m - lo, hi - m], fmt="--s", ms=4, capsize=3, color="0.3", label="MUSIC4 (localized sources)")
ax.set_xticks(x); ax.set_xticklabels([f"{p} dBm" for p in POWERS])
ax.set(xlabel="power of the val sources (all at the same power)", ylabel="median 3D error [m]",
       title="sources at fixed powers: ensemble, single-power networks, MUSIC4")
ax.set_ylim(bottom=0); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(OUT / "5_fixed_powers.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
**Table and verdicts.** `ens_true` and `ens_est` against the network trained at 20 dBm, paired on the same sources.
"""),
    ("code", when("READY", "no study yet", r"""
rows = []
for c in NETS:
    ref = errors("P20", c)
    for w in ["ens_true", "ens_est"]:
        m, lo, hi = med_ci(errors(w, c))
        dm, a, b, v = versus(errors(w, c), ref)
        rows.append(dict(test=c, way=w, median=m, ci=f"[{lo:.2f}, {hi:.2f}]", **{"vs P20 [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]"},
                         verdict=v))
F = pd.DataFrame(rows)
F.to_csv(OUT / "5_ensemble_fixed.csv", index=False)
display(F.style.format({"median": "{:.2f}"}).hide(axis="index"))
""")),
    ("md", r"""
## 6. Sources at random powers
**What it shows.** Every val source at a power drawn at random among 0, 10, 20 and 30 dBm (condition `mix`): the
network `mix` (trained on random powers), the two ensembles as references, the four single networks, and MUSIC4
(localized sources only), with their 95% intervals.

**How to read it.** This is the realistic case of sources with different powers. The lower the bar, the better;
the table below says which differences from `mix` are significant.
"""),
    ("code", when("READY", "no study yet", r"""
ways = ["mix", "ens_true", "ens_est"] + NETS
v = [med_ci(errors(w, "mix")) for w in ways]
mu = music("mix")
if mu is not None:
    ways = ways + ["MUSIC4"]
    v.append(med_ci(mu.dropna()))
m, lo, hi = map(np.array, zip(*v))
cols = ["C4", "C5", "C6", "C0", "C1", "C2", "C3", "0.4"][:len(ways)]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.bar(range(len(ways)), m, yerr=[m - lo, hi - m], capsize=4, color=cols, alpha=0.85)
for i, val in enumerate(m):
    ax.text(i, hi[i], f"{val:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(ways))); ax.set_xticklabels(ways)
ax.set(ylabel="median 3D error [m]", title="val sources at random powers (0, 10, 20, 30 dBm)")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout(); fig.savefig(OUT / "6_random_powers.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
**Median and tail by the power of the source.** The same test (every val source at a random power), with the sources
grouped by the power they were drawn at. For each way the line is the median 3D error and the coloured band reaches up
to the 95th percentile (p95): a wide band means a long tail of large errors. Ways: the multi-power network (`mix`),
`ens_est`, the networks trained at 20 and at 10 dBm, MUSIC4 (localized sources only).

**How to read it.** The median says how well a way localizes a typical source at that power, the top of the band how
bad its worst 5% are. A way is robust to unknown powers when both stay low at every power.
"""),
    ("code", when("READY", "no study yet", r"""
z = np.load(IN / "power_mix.npz")
drawn = pd.Series(np.array(POWERS)[z["true"]], index=z["ids"])
ways = [("mix", "C4", "multi-power network (mix)"), ("ens_est", "C6", "ens_est"), ("P20", "C2", "network trained at 20 dBm"),
        ("P10", "C1", "network trained at 10 dBm")]
series = {lab: (errors(w, "mix"), col) for w, col, lab in ways}
mu = music("mix")
if mu is not None:
    series["MUSIC4 (localized sources)"] = (mu.dropna(), "0.3")
fig, ax = plt.subplots(figsize=(8.5, 4.8))
rows = []
for lab, (e, col) in series.items():
    p = drawn.reindex(e.index)
    med = np.array([np.median(e[p == q]) for q in POWERS])
    p95 = np.array([np.percentile(e[p == q], 95) for q in POWERS])
    ax.plot(POWERS, med, "-o", ms=4, color=col, label=lab, ls="--" if lab.startswith("MUSIC") else "-")
    ax.fill_between(POWERS, med, p95, color=col, alpha=0.12)
    rows += [dict(way=lab, power=q, sources=int((p == q).sum()), median=a, p95=b) for q, a, b in zip(POWERS, med, p95)]
ax.set_xticks(POWERS)
ax.set(xlabel="power the source was drawn at [dBm]", ylabel="3D error [m]: line median, band up to p95",
       title="sources at random powers, by their power")
ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(OUT / "6_random_by_power.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
B = pd.DataFrame(rows)
B.to_csv(OUT / "6_random_by_power.csv", index=False)
display(B.pivot(index="way", columns="power", values=["median", "p95"]).style.format("{:.2f}"))
""")),
    ("md", r"""
**Table and verdicts.** Every way against the multi-power network `mix`, paired on the same sources, with the other
statistics of the 3D error. MUSIC4: every statistic and the paired comparison are on the sources it localizes
(`localized`: their share); when it localizes all of them the comparison is on the same sources as the others.
"""),
    ("code", when("READY", "no study yet", r"""
S = pd.read_csv(IN / "summary.csv")
ref = errors("mix", "mix")
rows = []
for w in ["mix", "ens_true", "ens_est"] + NETS:
    m, lo, hi = med_ci(errors(w, "mix"))
    r = dict(way=w, median=m, ci=f"[{lo:.2f}, {hi:.2f}]",
             **S[(S.condition == "mix") & (S.way == w)][["p90", "p95", "rmse", "mae"]].iloc[0].to_dict())
    if w != "mix":
        dm, a, b, v = versus(errors(w, "mix"), ref)
        r.update({"vs mix [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "verdict": v})
    rows.append(r)
if mu is not None:
    loc = mu.dropna()
    m, lo, hi = med_ci(loc)
    dm, a, b, v = versus(loc, ref)                                    # paired on the sources MUSIC4 localizes
    rows.append(dict(way="MUSIC4", median=m, ci=f"[{lo:.2f}, {hi:.2f}]", p90=np.percentile(loc, 90),
                     p95=np.percentile(loc, 95), rmse=np.sqrt(np.mean(loc ** 2)), mae=loc.mean(),
                     **{"vs mix [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "verdict": v}, localized=len(loc) / len(mu)))
Q = pd.DataFrame(rows)
Q.to_csv(OUT / "6_random_powers.csv", index=False)
display(Q.style.format({"median": "{:.2f}", "p90": "{:.2f}", "p95": "{:.2f}", "rmse": "{:.2f}", "mae": "{:.2f}",
                        "localized": "{:.1%}"}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 7. Summary
The answers of the sections above, from the numbers of this run.
"""),
    ("code", when("READY", "no study yet", r"""
best = {c: min(NETS, key=lambda n: np.median(errors(n, c))) for c in NETS}
print("2. best single network at each test power: " + ", ".join(f"{c}: {n}" for c, n in best.items()))
print(f"3. the network trained at 20 dBm covers {low20} to {high20} dBm")
print(f"4. the network trained at 10 dBm covers {low10} to {high10} dBm")
for w in ["ens_true", "ens_est"]:
    print(f"5. {w} against P20 at fixed powers: " + "; ".join(f"{r.test} {r.verdict}" for r in F[F.way == w].itertuples()))
q = Q.set_index("way")
print(f"6. random powers: mix {q.loc['mix', 'median']:.2f} m; " + "; ".join(
    f"{w} {q.loc[w, 'median']:.2f} m (against mix: {q.loc[w, 'verdict']})" for w in ["ens_true", "ens_est", "P20"]))
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("preliminary", "preliminary_power.ipynb").write_text(json.dumps(nb, indent=1))
print(f"preliminary_power written, {len(CELLS)} cells")

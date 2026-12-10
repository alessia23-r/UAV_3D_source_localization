"""
Builds notebooks/04_chart_maps.ipynb (run from the repo root: python notebooks/make/make_04_chart_maps.py).
Edit the cells here, not in the notebook: the notebook is rewritten every time.
"""
import json
from pathlib import Path

CELLS = [
    ("md", r"""
# 04 Chart maps
What the charts of the final models look like (`src/charting/common/final.py`): the architecture chosen for all the scenes (`choice.py`), on every trajectory, next to MUSIC4 on
the same test sources and waypoints. Every dot is a source, coloured by its true position in plan (hue = direction from the centre of the sources,
brightness = distance), so a good chart shows the same rainbow, possibly turned or mirrored.

- **Maps**: true positions, MUSIC4 estimates, raw chart (first two principal axes of the 32 numbers, no unit) and calibrated chart (the small calibration
  network on the known sources, draw 0).
- **Where the error is**: true positions coloured by the 3D error of MUSIC4 and of the model (mean over the draws), same colour scale, with the waypoints;
  the sources that MUSIC4 does not localize are grey crosses.

`SHOW` in the next cell: `"main"` for the serpentine of the tuning only, `"all"` for every trajectory. What is not there yet is skipped. Figures are saved in
`results/report/chart_maps/`. The maps of the screening are in `preliminary/preliminary_chart_maps`.
"""),
    ("code", r"""
import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "src").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from src.charting.common.calibrate import calibrate
from src.charting.common.data import load_received
from src.charting.common.report import errors, final_runs, music

SHOW = "main"                                             # "main" or "all"
OUT = ROOT / "results" / "report" / "chart_maps"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = final_runs()
if len(RUNS):
    RUNS = RUNS[RUNS["chosen"] & (RUNS["main"] | (SHOW == "all"))].sort_values(["scenario", "main"], ascending=[True, False])
print(f"{len(RUNS)} final networks to show" if len(RUNS) else "no final model yet (src.charting.common.final)")
"""),
    ("code", r"""
def colours(xy):
    d = xy - xy.mean(0)
    ang, r = (np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi)) % 1.0, np.hypot(d[:, 0], d[:, 1])
    return hsv_to_rgb(np.stack([ang, np.full_like(ang, 0.85), 0.45 + 0.55 * np.clip(r / np.percentile(r, 98), 0, 1)], 1))


def pca2(Z):
    Zc = Z - Z.mean(0)
    return Zc @ np.linalg.svd(Zc, full_matrices=False)[2][:2].T


def panel(ax, xy, col, title, box=None, q=None):
    if q is not None:
        ax.plot(q[:, 0], q[:, 1], ".", color="#8a94a6", ms=3)
    ax.scatter(xy[:, 0], xy[:, 1], c=col, s=7, linewidths=0)
    ax.set_title(title, fontsize=11)
    if box is None:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("chart axes have no unit", color="#8a94a6")
    else:
        ax.set(xlim=box[:2], ylim=box[2:], xlabel="x [m]", ylabel="y [m]"); ax.set_aspect("equal", adjustable="box")


def show(r, rec):
    d, sc, wp = r["folder"], r["scenario"], r["waypoints"]
    cfg, e = json.loads((d / "config.json").read_text()), errors(d)
    ev, keep = np.load(d / "errors.npz")["ids"], np.load(d / "errors.npz")["keep"]
    Z, q, tru = np.load(d / "chart.npz")["Z"], rec["q"][keep], rec["pos"][ev]
    P = calibrate(Z, rec["pos"], rec["split"]["trainval"], rec["mask"][:, keep].any(1), ev, cfg["calib"]["frac"], 1, net=cfg["calib"].get("net"))[0][0]
    col, pts = colours(tru[:, :2]), np.r_[tru[:, :2], q[:, :2]]
    pad = 0.05 * np.ptp(pts, 0)
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    box = (lo[0], hi[0], lo[1], hi[1])
    M = music(sc, wp, "test", len(keep) == len(rec["q"]))
    head = f"{sc}, waypoints {wp} ({len(q)}), {r['model']}, {len(ev)} test sources"

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    panel(axes[0, 0], tru, col, "True positions", box, q)
    if M is None:
        axes[0, 1].set_axis_off(); axes[0, 1].set_title("MUSIC4 not there yet")
    else:
        est = M[0].reindex(ev).values
        ok = np.isfinite(est).all(1)
        panel(axes[0, 1], est[ok], col[ok], f"MUSIC4 ({ok.sum()} of {len(ev)} localized)", box, q)
    panel(axes[1, 0], pca2(Z[ev]), col, "Chart, first two principal axes")
    panel(axes[1, 1], P, col, "Chart, calibrated (draw 0)", box, q)
    fig.suptitle(head, x=0.01, ha="left"); plt.tight_layout()
    fig.savefig(OUT / f"{sc}_{wp}_maps.png", dpi=150, facecolor="white"); plt.show()

    E = {"MUSIC4": None if M is None else M[1].reindex(ev).values, r["model"]: e[ev].values}
    vmax = np.nanpercentile(np.concatenate([x for x in E.values() if x is not None]), 95)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, (name, x) in zip(axes, E.items()):
        if x is None:
            ax.set_axis_off(); ax.set_title("MUSIC4 not there yet"); continue
        ok = np.isfinite(x)
        ax.plot(q[:, 0], q[:, 1], ".", color="#8a94a6", ms=3)
        im = ax.scatter(tru[ok, 0], tru[ok, 1], c=x[ok], cmap="viridis", vmin=0, vmax=vmax, s=12, linewidths=0)
        ax.plot(tru[~ok, 0], tru[~ok, 1], "x", color="#b0b0b0", ms=4)
        ax.set(xlim=box[:2], ylim=box[2:], xlabel="x [m]", ylabel="y [m]", title=f"{name}: median {np.nanmedian(x):.2f} m"); ax.set_aspect("equal", adjustable="box")
    fig.colorbar(im, ax=axes, label="3D error [m]", shrink=0.85)
    fig.suptitle(head, x=0.01, ha="left")
    fig.savefig(OUT / f"{sc}_{wp}_errors.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()


for sc in dict.fromkeys(RUNS["scenario"]) if len(RUNS) else []:
    rec = load_received(sc)
    for _, r in RUNS[RUNS["scenario"] == sc].iterrows():
        show(r, rec)
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("04_chart_maps.ipynb").write_text(json.dumps(nb, indent=1))
print(f"04_chart_maps written, {len(CELLS)} cells")

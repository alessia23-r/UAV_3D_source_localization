"""What the notebooks 04 and 08 read: the final models and MUSIC4 on the same sources and waypoints."""
import json

import numpy as np
import pandas as pd

from src.charting.common.data import ROOT

FINAL = ROOT / "results" / "final"


def final_runs(root=FINAL):
    """One row per final network: scene, scenario, waypoints, model, chosen (the architecture chosen for all the scenes),
    supervised (the supervised reference), main (the serpentine of the tuning), W, folder."""
    f, rows = root / "choice.json", []
    if not f.exists():
        return pd.DataFrame()
    c = json.loads(f.read_text())
    for scene, ch in c["scenes"].items():
        for f in sorted(root.glob(f"{scene}_*/*/*/metrics.json")):
            d = f.parent
            sc, wp, m = d.parts[-3:]
            rows.append(dict(scene=scene, scenario=sc, waypoints=wp, model=m.replace("_", " "), chosen=m == c["model"], supervised=m.startswith("supervised_"),
                             main=sc.endswith("_lawn") and wp == ch["waypoints"], W=len(np.load(d / "errors.npz")["keep"]), folder=d))
    return pd.DataFrame(rows)


def errors(folder):
    """3D error of every source, mean over the draws of the known sources."""
    z = np.load(folder / "errors.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


def music_file(scenario, waypoints, which="test", whole=False):
    """The MUSIC4 file of these waypoints, None if there is none.
    whole: the waypoints are all those of the scenario, so the file without their name is good too."""
    d = ROOT / "results" / "music"
    names = ([f"{scenario}_{which}_{waypoints}"] if waypoints != "all" else []) + ([f"{scenario}_{which}"] if whole or waypoints == "all" else [])
    return next((d / f"{n}.npz" for n in names if (d / f"{n}.npz").exists()), None)


def music(scenario, waypoints, which="test", whole=False):
    """(estimates, 3D error) of MUSIC4 per source, None if there is no file; NaN: not localized."""
    f = music_file(scenario, waypoints, which, whole)
    if f is None:
        return None
    z = np.load(f)
    return pd.DataFrame(z["est"], index=z["ids"]), pd.Series(np.linalg.norm(z["est"] - z["true"], axis=1), index=z["ids"])


def music_hv(scenario, waypoints, which="test", whole=False):
    """Horizontal (e2d) and vertical (ez) error of MUSIC4 per source, None if there is no file; NaN: not localized."""
    f = music_file(scenario, waypoints, which, whole)
    if f is None:
        return None
    z = np.load(f)
    d = z["est"] - z["true"]
    return pd.DataFrame(dict(e2d=np.linalg.norm(d[:, :2], axis=1), ez=np.abs(d[:, 2])), index=z["ids"])

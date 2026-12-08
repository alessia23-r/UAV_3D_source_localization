"""What the notebooks 03 and 07 read: the final models and MUSIC4 on the same sources and waypoints."""
import json

import numpy as np
import pandas as pd

from src.charting.common.data import ROOT

FINAL = ROOT / "results" / "final"


def final_runs(root=FINAL):
    """One row per final network: scene, scenario, waypoints, model, chosen (the model chosen for the scene), main (the
    serpentine of the tuning), W, folder."""
    rows = []
    for c in sorted(root.glob("*.json")):
        ch = json.loads(c.read_text())
        for f in sorted(root.glob(f"{c.stem}_*/*/*/metrics.json")):
            d = f.parent
            sc, wp, m = d.parts[-3:]
            rows.append(dict(scene=c.stem, scenario=sc, waypoints=wp, model=m.replace("_", " "), chosen=m == ch["model"],
                             main=sc.endswith("_lawn") and wp == ch["waypoints"], W=len(np.load(d / "errors.npz")["keep"]), folder=d))
    return pd.DataFrame(rows)


def errors(folder):
    """3D error of every source, mean over the draws of the known sources."""
    z = np.load(folder / "errors.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


def music(scenario, waypoints, which="test", whole=False):
    """(estimates, 3D error) of MUSIC4 per source, None if there is no file; NaN: not localized.
    whole: the waypoints are all those of the scenario, so the file without their name is good too."""
    d = ROOT / "results" / "music"
    names = ([f"{scenario}_{which}_{waypoints}"] if waypoints != "all" else []) + ([f"{scenario}_{which}"] if whole or waypoints == "all" else [])
    f = next((d / f"{n}.npz" for n in names if (d / f"{n}.npz").exists()), None)
    if f is None:
        return None
    z = np.load(f)
    return pd.DataFrame(z["est"], index=z["ids"]), pd.Series(np.linalg.norm(z["est"] - z["true"], axis=1), index=z["ids"])

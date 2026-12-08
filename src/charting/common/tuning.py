"""
Hyperparameter tuning with Optuna: one study per scenario, pipeline (csi, feat) and head (mlp, gru, lstm, tf).
The search space and the rules of the study are in experiments/tuning.json.

The first trials are the points of a Sobol sequence (the same ones for every study with the same space), so they cover
the space evenly; they are computed here because the Sobol sampler of Optuna draws the lists of values at random.
"""
import json

import numpy as np
from scipy.stats import qmc

from src.charting.common.data import ROOT
from src.charting.common.train import default_config, merge, set_path

TUNING = ROOT / "experiments" / "tuning.json"


def load(f=TUNING):
    return {k: v for k, v in json.loads(f.read_text()).items() if not k.startswith("_")}


def space(tun, head):
    """Hyperparameters of a study: the common ones and those of the head."""
    return {**tun["space"], **tun["heads"][head]}


def suggest(trial, sp):
    """One value per hyperparameter, proposed by Optuna."""
    out = {}
    for k, v in sp.items():
        if isinstance(v, list):
            out[k] = trial.suggest_categorical(k, v)
        else:
            (kind, (lo, hi)), = v.items()
            out[k] = trial.suggest_float(k, lo, hi, log={"range": False, "log": True}[kind])
    return out


def sobol(sp, n, seed=0):
    """The first n points of a scrambled Sobol sequence, as values of the hyperparameters."""
    u = qmc.Sobol(len(sp), scramble=True, rng=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    out = []
    for row in u:
        p = {}
        for (k, v), x in zip(sp.items(), row):
            if isinstance(v, list):
                p[k] = v[min(int(x * len(v)), len(v) - 1)]
            else:
                (kind, (lo, hi)), = v.items()
                y = lo * (hi / lo) ** x if kind == "log" else lo + (hi - lo) * x
                p[k] = float(np.clip(y, lo, hi))
        out.append(p)
    return out


def config(tun, scenario, pipeline, head, params):
    """Full config of a trial, as train.py wants it."""
    cfg = merge(default_config(pipeline), tun["base"])
    cfg["model"]["head"] = head
    for k, v in params.items():
        set_path(cfg, k, json.dumps(v))
    return dict(cfg, pipeline=pipeline, waypoints=tun["waypoints"][scenario], eval_set="val")

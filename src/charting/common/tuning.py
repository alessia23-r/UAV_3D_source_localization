"""
Hyperparameter tuning with Optuna: one study per scenario, pipeline (csi, feat) and head (mlp, gru, lstm, tf).
The search space and the rules of the study are in experiments/tuning.json.

    python -m src.charting.common.tuning --scenario rural_lawn --pipeline feat --head gru [--workers 4]

    python -m src.charting.common.tuning --scenario rural_lawn --supervised                   (after choice.py: the supervised
        reference of supervised.py, on the chosen architecture, same rules, in results/supervised/ instead of results/optuna/)

    python -m src.charting.common.tuning --scenario rural_lawn --inputs       (only writes the input files, before the studies)

One process per worker, each on its own GPU (default: all the visible ones), all on the same study. A worker that ends a
trial asks for the next one; the TPE sampler uses every finished trial and stays away from the ones still running.
Run the same command again after a stop: the finished trials are kept, the interrupted ones start again from zero.

Output in results/optuna/<scenario>/<pipeline>_<head>/: study.log (the database of Optuna), tuning.json (the rules used),
trials.csv (one row per trial, written at the end), worker_<i>.log, trial_<number>/.

The first trials are the points of a Sobol sequence (the same ones for every study with the same space), so they cover
the space evenly; they are computed here because the Sobol sampler of Optuna draws the lists of values at random.

A trial trains one network (train.py) and gives Optuna the median 3D error on the validation sources, averaged over the
draws of the known sources. During the training the same error, with one draw, decides if the trial is stopped.
Output of a trial in <study>/trial_<number>/: config.json always; metrics.json (errors, chart quality, complexity),
errors.npz, chart.npz and model.pt only for the completed ones.
"""
import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import optuna
import torch
from scipy.stats import qmc

from src.charting.common import choice, supervised, train
from src.charting.common.complexity import inference_ms, network_cost
from src.charting.common.data import ROOT
from src.charting.common.train import default_config, merge, set_path

TUNING = ROOT / "experiments" / "tuning.json"
OUT = ROOT / "results" / "optuna"
STATE = optuna.trial.TrialState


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


def mean_links(data):
    """Mean number of usable waypoints of the train and val sources that the drone hears."""
    n = data["mask"][np.r_[data["split"]["train"], data["split"]["val"]]].sum(1)
    return float(n[n > 0].mean())


def measure(cfg, data, Z, net, info, cost, device):
    """Errors on the val sources and everything about the complexity, after the training."""
    mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    met, err = train.evaluate(Z, data["pos"], data["split"], data["mask"], cfg, device)
    met.update(info, **cost, step_ms=1000 * info["train_s"] / cfg["train"]["steps"], mem_gb=mem,
               infer_ms=inference_ms(net, data["X"].shape[2], data["mask"].shape[1], device))
    return met, dict(err, keep=data["keep"])


RESUME_EVERY = 1800.0     # seconds between two saves of a running trial


def resume_point(study_dir, params, log, on_load):
    """Where a trial saves its training: one file per set of parameters, so the same trial put back in the queue after
    a stop (time limit of a job, prepare) finds it and goes on from there instead of from step 0. The file goes away
    when the trial ends."""
    key = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]
    on = lambda st: (log(f"  pruning reports kept from before the stop: {st['reports']}"), on_load(st))  # noqa: E731
    return train.Resume(study_dir / "resume" / f"{key}.pt", RESUME_EVERY, {"reports": []}, on)


def objective(trial, tun, data, scenario, pipeline, head, out, device=None):
    """One trial: data from train.load, out the folder of the study. Returns the median 3D error [m]."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = config(tun, scenario, pipeline, head, suggest(trial, space(tun, head)))
    X, mask, pos, split = data["X"], data["mask"], data["pos"], data["split"]
    out = out / f"trial_{trial.number:03d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, scenario=scenario, name=out.name), indent=2))
    cost = network_cost(cfg, X.shape[2], mask.shape[1], mean_links(data))
    for k, v in cost.items():                                         # known before the training: saved for every trial
        trial.set_user_attr(k, v)
    one_draw = merge(cfg, {"calib": {"draws": 1}})

    def on_check(share, Z):
        if not np.isfinite(Z).all():
            raise optuna.TrialPruned("the training diverged")
        med = train.evaluate(Z, pos, split, mask, one_draw, device)[0]["median"]
        res.state["reports"].append((share, med))
        trial.report(med, round(100 * share))
        if trial.should_prune():
            raise optuna.TrialPruned(f"median {med:.2f} m at {share:.0%}")

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    log = train.Log(out / "log.txt")
    res = resume_point(out.parent, trial.params, log, lambda st: [trial.report(m, round(100 * s)) for s, m in st["reports"]])
    full = False
    try:
        Z, net, info = train.fit(cfg, X, mask, pos, split, log, device, data["cols"], tun["checks"], on_check,
                                 data["scale"], resume=res)
    except torch.OutOfMemoryError:
        full = True
    except optuna.TrialPruned:
        res.remove()
        raise
    res.remove()                                                      # the trial is over: nothing to go on from
    if full:                                                          # outside the except: there the tensors are still alive
        gc.collect()
        trial.set_user_attr("oom", True)
        raise optuna.TrialPruned("not enough GPU memory")             # for the sampler it is a bad trial, not a missing one
    if not np.isfinite(Z).all():
        raise optuna.TrialPruned("the training diverged")
    met, err = measure(cfg, data, Z, net, info, cost, device)
    train.save(out, met, err, Z, net)
    for k, v in met.items():
        trial.set_user_attr(k, v)
    log(f"trial {trial.number}: median {met['median']:.2f}  p90 {met['p90']:.2f}  MAE {met['mae']:.2f} m  |  "
        f"{met['params'] / 1e6:.2f} M parameters, {met['flops_max'] / 1e9:.2f} GFLOP per source  |  {met['train_s']:.0f} s")
    return met["median"]


@contextlib.contextmanager
def locked(f, wait=True):
    """Only one process at a time in this block."""
    with open(f, "w") as h:
        fcntl.flock(h, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield h


def open_study(out, tun, workers=1, seed=0):
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(out / "study.log")))
    sampler = optuna.samplers.TPESampler(multivariate=True, constant_liar=True, seed=seed,
                                         n_startup_trials=max(1, tun["sobol"] - workers + 1))    # TPE right after Sobol
    pruner = optuna.pruners.MedianPruner(n_startup_trials=tun["sobol"], n_warmup_steps=0)
    return optuna.create_study(study_name="study", storage=storage, sampler=sampler, pruner=pruner, direction="minimize",
                               load_if_exists=True)


def prepare(out, tun, scenario, head):
    """Before the workers start: a new study gets its Sobol points, an interrupted one gets back its broken trials."""
    rules = dict(tun, space=space(tun, head), waypoints=tun["waypoints"][scenario])
    rules = {k: v for k, v in rules.items() if k not in ("heads", "trials")}          # more trials can be asked later
    f = out / "tuning.json"
    if f.exists() and json.loads(f.read_text()) != rules:
        raise SystemExit(f"{f} differs from experiments/tuning.json: a study cannot change its rules, move its folder away")
    f.write_text(json.dumps(rules, indent=2))
    study = open_study(out, tun)
    if not study.trials:
        for p in sobol(rules["space"], tun["sobol"]):
            study.enqueue_trial(p)
    for t in study.get_trials(states=(STATE.RUNNING,)):
        study.tell(t.number, state=STATE.FAIL)
        params = t.params or t.system_attrs.get("fixed_params", {})
        if params:
            study.enqueue_trial(params)
        print(f"trial {t.number} was interrupted, it starts again", flush=True)
    return study


def done(out, tun):
    """True when the study in out has all its trials (completed or pruned) and none is running: what the cross validation
    needs before it takes the best trial."""
    if not (out / "study.log").exists():
        return False
    study = open_study(out, tun)
    n = len(study.get_trials(deepcopy=False, states=(STATE.COMPLETE, STATE.PRUNED)))
    return n >= tun["trials"] and not study.get_trials(deepcopy=False, states=(STATE.RUNNING,))


def next_trial(study, tun, sp, lock):
    """The next trial with its hyperparameters, None when the study has all its trials."""
    with locked(lock):                                                # otherwise two workers could both take the last one
        if len(study.get_trials(deepcopy=False, states=(STATE.RUNNING, STATE.COMPLETE, STATE.PRUNED))) >= tun["trials"]:
            return None
        trial = study.ask()
        suggest(trial, sp)
        return trial


def memory():
    """RAM of this process and GPU memory held by torch, now (GB)."""
    ram = next((int(l.split()[1]) / 2 ** 20 for l in open("/proc/self/status") if l.startswith("VmRSS")), float("nan"))
    if not torch.cuda.is_available():
        return f"RAM {ram:.1f} GB"
    return (f"RAM {ram:.1f} GB, GPU allocated {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB, "
            f"reserved {torch.cuda.memory_reserved() / 2 ** 30:.1f} GB")


def work(out, tun, data, scenario, pipeline, head, worker=0, workers=1, device=None):
    """Trials one after the other until the study is complete. An error stops the worker and leaves its trial open:
    the next launch starts it again."""
    seed = 1000 * worker + len(open_study(out, tun).trials)           # a new sequence after every launch
    study = open_study(out, tun, workers, seed)
    while (trial := next_trial(study, tun, space(tun, head), out / "ask.lock")) is not None:
        try:
            value = objective(trial, tun, data, scenario, pipeline, head, out, device)
        except optuna.TrialPruned as e:
            print(f"trial {trial.number} stopped: {e}", flush=True)
            study.tell(trial, state=STATE.PRUNED)
        else:
            study.tell(trial, value)
        gc.collect()
        print(f"trial {trial.number}: {memory()}", flush=True)       # to see if the memory grows from trial to trial


def report(study, out):
    study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "intermediate_values", "datetime_start",
                                  "datetime_complete")).to_csv(out / "trials.csv", index=False)
    n = {s.name.lower(): len(study.get_trials(deepcopy=False, states=(s,))) for s in STATE}
    print(f"{out}: " + ", ".join(f"{v} {k}" for k, v in n.items() if v))
    if n["complete"]:
        b = study.best_trial
        print(f"best trial {b.number}: median {b.value:.2f} m, p90 {b.user_attrs['p90']:.2f} m, "
              f"{b.user_attrs['params'] / 1e6:.2f} M parameters\n{json.dumps(b.params, indent=2)}")


def run_jobs(jobs, module):
    """Processes `python -m module <arguments>`, one at a time on every visible GPU.
    jobs: (name, arguments, log file). Returns how many failed."""
    gpus, free = visible_gpus(), Queue()
    for g in gpus or [None]:
        free.put(g)

    def job(name, args, log):
        g = free.get()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g) if g is not None else None
            if env is not None:                                       # the cores shared among the processes (HostInputs)
                env.setdefault("OMP_NUM_THREADS", str(max(1, len(os.sched_getaffinity(0)) // len(gpus))))
            with open(log, "w") as f:
                bad = subprocess.call([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            print(f"{name}: " + (f"ERROR, see {log}" if bad else "done"), flush=True)
            return bool(bad)
        finally:
            free.put(g)

    with ThreadPoolExecutor(max(1, len(gpus))) as pool:
        return sum(pool.map(lambda j: job(*j), jobs))


def short(folder):
    return folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder


def visible_gpus():
    return [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or \
        [str(i) for i in range(torch.cuda.device_count())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--pipeline", choices=train.PIPELINES)
    ap.add_argument("--head", choices=("mlp", "gru", "lstm", "tf"))
    ap.add_argument("--supervised", action="store_true", help="the supervised reference, on the architecture chosen by choice.py")
    ap.add_argument("--inputs", action="store_true", help="write the input files of both pipelines and stop")
    ap.add_argument("--workers", type=int, default=None, help="default: one per visible GPU")
    ap.add_argument("--rules", type=Path, default=TUNING, help="another file like experiments/tuning.json")
    ap.add_argument("--out", type=Path, default=None, help="default: results/optuna, or results/supervised")
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--done", action="store_true", help="only say if the study is complete (exit code 0) or not (1)")
    a = ap.parse_args()
    tun = load(a.rules)
    if a.scenario not in tun["waypoints"]:
        raise SystemExit(f"{a.scenario}: choose its waypoints in {a.rules}")
    if a.inputs:
        for p in train.PIPELINES:
            d = train.load(a.scenario, config(tun, a.scenario, p, "mlp", {}))
            print(f"{a.scenario} {p}: input of {len(d['keep'])} waypoints ready", flush=True)
        return
    if a.supervised:
        tun = merge(tun, {"base": {"method": "supervised"}})
        if not (a.pipeline or a.head):
            a.pipeline, a.head = choice.load()["model"].split("_")
    if not (a.pipeline and a.head):
        ap.error("--pipeline and --head are needed")
    out = (a.out or (supervised.OUT if a.supervised else OUT)) / a.scenario / f"{a.pipeline}_{a.head}"
    if a.done:
        ok = done(out, tun)
        print(f"{out}: " + ("complete" if ok else f"not complete yet (fewer than {tun['trials']} trials, or some running)"), flush=True)
        raise SystemExit(0 if ok else 1)
    cfg = config(tun, a.scenario, a.pipeline, a.head, {})
    if a.worker is not None:
        work(out, tun, train.load(a.scenario, cfg), a.scenario, a.pipeline, a.head, a.worker, a.workers)
        return
    out.mkdir(parents=True, exist_ok=True)
    gpus = visible_gpus()
    workers = a.workers or max(1, len(gpus))
    try:
        with locked(out / "study.lock", wait=False) as lock:
            study = prepare(out, tun, a.scenario, a.head)
            train.load(a.scenario, cfg)                               # writes the input matrix once, before the workers read it
            procs = []
            for i in range(workers):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)]) if gpus else None
                with open(out / f"worker_{i}.log", "a") as log:
                    procs.append(subprocess.Popen([sys.executable, "-m", "src.charting.common.tuning", *sys.argv[1:],
                                                   "--workers", str(workers), "--worker", str(i)],
                                                  cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                  pass_fds=(lock.fileno(),)))      # locked while a worker lives
            print(f"{out}: {workers} workers, GPU {gpus or 'none'}", flush=True)
            codes = [p.wait() for p in procs]
            report(study, out)
    except BlockingIOError:
        raise SystemExit(f"{out}: this study is already running")
    if any(codes):
        raise SystemExit(f"a worker stopped with an error, see {out}/worker_*.log; then run the same command again")


if __name__ == "__main__":
    main()

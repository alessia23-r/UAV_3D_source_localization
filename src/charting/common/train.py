"""
One charting run, for either pipeline:

    python -m src.charting.common.train --pipeline csi|feat --scenario rural_circle --name base_s0
                                        [--config <json with changes>] [--set model.head=tf --set train.steps=16000]

The config is configs/<pipeline>.json plus the changes. The pipeline gives the input (src/charting/<pipeline>/
input.py) and the networks (src/charting/<pipeline>/models.py); everything else is common: triplets from the
true positions, loss, training loop, calibration on the known sources, errors. With "method": "supervised" in the config the same
network learns the positions directly (supervised.py).

Output in results/charting/<scenario>/<pipeline>/<name>/:
    config.json    the full config of the run
    metrics.json   median / p90 / p95 / RMSE / MAE of the 3D error, 2D and vertical median, chart quality (TW, CT, KS of
                   the chart against the true positions, src/metrics/metrics.py), number of sources, parameters,
                   training time, share of active triplets at the end
    errors.npz     ids of the evaluated sources, 3D / 2D / vertical errors per draw (draws, n), keep (waypoints used)
    chart.npz      Z (S, odim) of every source (supervised: the estimated positions, (S, 3))
    model.pt       weights
    log.txt        what is printed
The evaluated sources are the `eval_set` sources (val for the screening, test for the final comparison)
with at least one usable waypoint among the kept ones (config "waypoints", src/common/waypoints.py). With eval_set test the final model is trained on train + val (80% of the
sources) and its known sources are drawn from them; the screening (val) trains on train only (70%).
"""
import argparse
import copy
import importlib
import json
import os
import warnings
import time
from pathlib import Path

import numpy as np
import torch

from src.charting.common.blocks import n_params
from src.charting.common.calibrate import calibrate
from src.charting.common.data import CACHE, ROOT, load_received, mix
from src.common.config import P_TX_DBM
from src.charting.common import supervised
from src.charting.common.losses import triplet, multi_view
from src.charting.common.triplets import TrueTriplets
from src.common.waypoints import select
from src.metrics.metrics import STATS, chart_quality, loc_stats

PIPELINES = ("csi", "feat")


def default_config(pipeline):
    cfg = json.loads((ROOT / "configs" / f"{pipeline}.json").read_text())
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def pipeline_modules(pipeline):
    assert pipeline in PIPELINES, pipeline
    return (importlib.import_module(f"src.charting.{pipeline}.input"),
            importlib.import_module(f"src.charting.{pipeline}.models"))


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def set_path(cfg, path, value):
    """--set a.b=value: value parsed as JSON when possible (numbers, lists, true/false), else a string."""
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    d = cfg
    keys = path.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


class Log:
    def __init__(self, f):
        self.f = open(f, "a") if f else None

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.f:
            self.f.write(s + "\n")
            self.f.flush()


def standardise(X, mask, train, keep, max_rows=200_000, seed=0, scale=None):
    """Mean and std per component over the usable rows of the train sources (a random subset of rows).
    mask has only the kept waypoints, keep their columns in X, scale a factor per source (None: 1)."""
    s, w = np.nonzero(mask[train])
    s = np.asarray(train)[s]
    if len(s) > max_rows:
        k = np.random.default_rng(seed).choice(len(s), max_rows, replace=False)
        s, w = s[k], w[k]
    order = np.argsort(s, kind="stable")
    rows = np.asarray(X[s[order], keep[w[order]]], np.float32)
    if scale is not None:
        rows = rows * scale[s[order], None]
    return rows.mean(0), rows.std(0) + 1e-6


def to_device(X, mask, mu, sd, device, keep, chunk=1024, scale=None):
    S, D, W = X.shape[0], X.shape[2], len(keep)
    Xg = torch.empty((S, W, D), dtype=torch.float16, device=device)
    for i in range(0, S, chunk):
        x = np.asarray(X[i:i + chunk], np.float32)[:, keep]
        if scale is not None:
            x = x * scale[i:i + chunk, None, None]
        x = (x - mu) / sd
        x[~mask[i:i + chunk]] = 0
        Xg[i:i + chunk] = torch.from_numpy(x.astype(np.float16)).to(device)
    return Xg


class HostInputs:
    """The input matrix left where it is (X memory mapped on the disk, or in RAM): every batch is read, standardised,
    converted to float16 and moved to the device only when it is asked for, with the same operations, in the same order,
    as to_device. So a batch holds exactly the numbers of the same rows of the matrix that to_device would put on the
    device: the training does not change, only the memory it needs on the device (one batch instead of the whole matrix).
    Indexing as with that matrix: a tensor or array of rows (repeated rows allowed) or a slice; len() is S.
    Only the copy of the rows is done on the host, by torch with all its threads; the float32 rows then go to the device,
    where the standardisation is done (same float32 operations, so the same numbers: tests/test_host_inputs.py). With
    numpy on one core this took several seconds per batch on urbandlr (4.6 GB) and the GPU waited."""

    def __init__(self, X, mask, mu, sd, device, keep, scale=None):
        self.X, self.device = X, device
        with warnings.catch_warnings():                                    # a memory mapped file is read only: never written
            warnings.simplefilter("ignore", UserWarning)
            self.Xt = torch.from_numpy(np.asarray(X))
        self.keep = torch.from_numpy(np.asarray(keep, np.int64))
        self.mask = torch.from_numpy(np.asarray(mask, bool)).to(device)
        self.mu = torch.from_numpy(np.asarray(mu, np.float32)).to(device)
        self.sd = torch.from_numpy(np.asarray(sd, np.float32)).to(device)
        self.scale = None if scale is None else torch.from_numpy(np.asarray(scale, np.float32)).to(device)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        rows = np.arange(len(self))[idx] if isinstance(idx, slice) else \
            (idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx))
        u, inv = np.unique(rows, return_inverse=True)                  # sorted rows: faster on a memory mapped file
        ut = torch.from_numpy(u.astype(np.int64))
        x = self.Xt[ut[:, None], self.keep[None, :]].to(self.device, torch.float32)
        ud = ut.to(self.device)
        if self.scale is not None:
            x = x * self.scale[ud, None, None]
        x = (x - self.mu) / self.sd
        x[~self.mask[ud]] = 0
        return x.half()[torch.from_numpy(inv.ravel().astype(np.int64)).to(self.device)]


HOST_SHARE = 0.4          # matrix larger than this share of the memory of the GPU: left on the host


def inputs(X, mask, mu, sd, device, keep, scale=None, log=print):
    """The standardised inputs for the network: the whole matrix on the device (to_device) or, when it would take more
    than HOST_SHARE of the memory of the GPU, left on the host and moved batch by batch (HostInputs). The two give the
    same numbers (tests/test_host_inputs.py). Environment variable CHART_INPUTS=gpu or host forces one of them."""
    S, W, D = X.shape[0], len(keep), X.shape[2]
    need = S * W * D * 2                                               # float16
    where = os.environ.get("CHART_INPUTS", "auto")
    if where == "auto":
        dev = torch.device(device)
        total = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else float("inf")
        where = "host" if need > HOST_SHARE * total else "gpu"
    log(f"inputs {need / 2 ** 30:.1f} GB in float16: {'on the device' if where == 'gpu' else 'left on the host, moved batch by batch'}")
    if where == "host":
        return HostInputs(X, mask, mu, sd, device, keep, scale=scale)
    return to_device(X, mask, mu, sd, device, keep, scale=scale)


def optimizer(net, lr, wd):
    """AdamW; the weight decay acts only on the weights, not on biases, normalisation layers and learned tokens."""
    decay = [p for n, p in net.named_parameters() if p.ndim > 1 and n.split(".")[-1] not in ("uw", "cls")]
    ids = {id(p) for p in decay}
    rest = [p for p in net.parameters() if id(p) not in ids]
    return torch.optim.AdamW([dict(params=decay, weight_decay=wd), dict(params=rest, weight_decay=0.0)], lr=lr)


def chart(net, Xg, Mg, chunk=512):
    """Chart point of every source (S, odim)."""
    net.eval()
    with torch.no_grad():
        return torch.cat([net(Xg[i:i + chunk].float(), Mg[i:i + chunk])[0] for i in range(0, len(Xg), chunk)]).cpu().numpy()


class Resume:
    """Where fit saves the state of its training (net, optimiser, scheduler, step, random generators) every `every`
    seconds, to go on from there after a stop (time limit of a job) with the same numbers as a training never stopped.
    state: a dict of the caller saved with it (the tuning keeps its pruning reports there); on_load(state) is called
    after a load. stop_at: only for the tests, fit stops by itself right after saving at that step."""

    class Stop(Exception):
        pass

    def __init__(self, path, every=1800.0, state=None, on_load=None, stop_at=None):
        self.path, self.every, self.on_load, self.stop_at = Path(path), every, on_load, stop_at
        self.state = {} if state is None else state

    def save(self, step, net, opt, sched, gens, info, train_s):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.uname().nodename}_{os.getpid()}.tmp")   # two processes never write one file
        torch.save(dict(step=step, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        rng=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                        gens=[g.get_state() for g in gens], info=info, train_s=train_s, state=self.state), tmp)
        os.replace(tmp, self.path)                                    # never half a file, even if the job ends here

    def load(self, net, opt, sched, gens, device):
        """The saved state into net, opt, sched and gens; None if the file cannot be read (22 December 2026: a broken
        file stopped a worker of the tuning at every start), which is then moved to <name>.bad and nothing is changed."""
        try:
            ck = torch.load(self.path, map_location="cpu", weights_only=False)  # generator states must stay on the CPU;
        except Exception:                                             # load_state_dict copies the rest to the device
            self.path.replace(self.path.with_suffix(".bad"))
            return None
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"])
        if ck["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["rng_cuda"])
        for g, s in zip(gens, ck["gens"]):
            g.set_state(s)
        self.state.update(ck["state"])
        if self.on_load:
            self.on_load(self.state)
        return ck["step"], ck["info"], ck["train_s"]

    def remove(self):
        self.path.unlink(missing_ok=True)


def fit(cfg, X, mask, pos, split, log=print, device=None, keep=None, checks=(), on_check=None,
        scale=None, resume=None, on_step=None):
    """Core of a run, without files: returns the chart Z (supervised: the positions), the network and training info.
    mask (S, W) has only the kept waypoints, keep their columns in X (None: all), scale a factor per source (None: 1).
    After each share of the steps in checks (e.g. 0.5, 0.75) on_check(share, Z) gets the chart so far; it may raise to
    stop the run (pruning). A check does not change the training, and its time is not counted in train_s.
    resume (Resume): the state is saved there regularly and, if it exists, the training goes on from it.
    on_step(step, net) is called after every optimiser step (the profiler of complexity.py); it does not change the training."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc, lc, mc = cfg["train"], cfg["loss"], cfg["model"]
    torch.manual_seed(tc["seed"])
    keep = np.arange(X.shape[1]) if keep is None else np.asarray(keep)
    S, W, D = X.shape[0], len(keep), X.shape[2]
    assert mask.shape == (S, W), (mask.shape, S, W)
    train = split["train"]
    has_input = mask.any(1)
    mu, sd = standardise(X, mask, train, keep, seed=tc["seed"], scale=scale)
    Xg = inputs(X, mask, mu, sd, device, keep, scale=scale, log=log)
    Mg = torch.from_numpy(mask).float().to(device)
    sup = supervised.is_supervised(cfg)
    trip = supervised.Sources(train, has_input, device, tc["seed"]) if sup else \
        TrueTriplets(pos, train, has_input, device=device, seed=tc["seed"], **cfg["triplets"])
    _, models = pipeline_modules(cfg["pipeline"])
    net = models.Net(D, W, mc["row"], mc["head"], mc["size"], mc["odim"], link_head=lc["mv"] > 0,
                     dims=mc.get("dims"))
    if sup:
        net = supervised.Position(net, 2 if cfg["pipeline"] == "feat" else 1, mc["odim"], pos[trip.ids.cpu().numpy()])
        true = torch.from_numpy(np.asarray(pos, np.float32)).to(device)
    net = net.to(device)
    opt = optimizer(net, tc["lr"], tc.get("wd", 0.0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=tc["steps"],
                                                pct_start=float(tc["warmup"]))
    check_at = {round(f * tc["steps"]): f for f in checks}
    log(f"{'supervised, ' if sup else ''}pipeline {cfg['pipeline']}, input {cfg['input']} D={D} W={W}, train {len(train)} ({trip.n} with input), "
        f"model {mc}, parameters {n_params(net) / 1e6:.2f} M, device {device}")
    info, start, done_s = {}, 0, 0.0
    if resume is not None and resume.path.exists():
        got = resume.load(net, opt, sched, [trip.g], device)
        if got is None:
            log(f"  saved state unreadable, moved to {resume.path.with_suffix('.bad').name}: the training starts from step 0")
        else:
            start, info, done_s = got
            log(f"  resumed at step {start} ({done_s:.0f} s of training already done)")
    t0 = time.time() - done_s
    saved = time.time()
    for step in range(start, tc["steps"]):
        net.train()
        if sup:
            idx = trip.sample(3 * tc["batch"])                        # as many sources as in a batch of triplets
            p, ps, _ = net(Xg[idx].float(), Mg[idx])
            loss, parts = supervised.loss(net, p, ps, true[idx], lc["aux"])
        else:
            A, B, C = trip.sample(tc["batch"])
            n = len(A)
            idx = torch.cat([A, B, C])
            mk = Mg[idx]
            z, zs, rs = net(Xg[idx].float(), mk)
            loss, act = triplet(z, n, lc["margin"], lc["kind"])
            parts = {"tri": loss.item()}
            if len(zs) > 1 and lc["aux"] > 0:
                for k, zb in enumerate(zs):
                    lb, _ = triplet(zb, n, lc["margin"], lc["kind"])
                    loss = loss + lc["aux"] * lb
                    parts[f"aux{k}"] = lb.item()
            if lc["mv"] > 0:
                lm = multi_view(net, z, rs, mk, n)
                loss = loss + lc["mv"] * lm
                parts["mv"] = lm.item()
            info["active_end"] = act.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if on_step is not None:
            on_step(step, net)
        if step % 1000 == 0 or step == tc["steps"] - 1:
            log(f"  step {step:6d}  loss {loss.item():.4f}  " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items())
                + (f"  active {info['active_end']:.3f}" if info else "") + f"  [{time.time() - t0:.0f} s]")
        if step + 1 in check_at:
            t1 = time.time()
            with torch.random.fork_rng():                             # the calibration sets the seed: keep ours
                on_check(check_at[step + 1], chart(net, Xg, Mg))
            t0 += time.time() - t1
        if resume is not None and step + 1 < tc["steps"] and (time.time() - saved >= resume.every or
                                                               resume.stop_at == step + 1):
            resume.save(step + 1, net, opt, sched, [trip.g], info, time.time() - t0)
            saved = time.time()
            if resume.stop_at == step + 1:
                raise Resume.Stop(step + 1)
    train_s = time.time() - t0
    return chart(net, Xg, Mg), net, dict(info, train_s=train_s, params=n_params(net))


def evaluate(Z, pos, split, mask, cfg, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    has_input = mask.any(1)
    ev = split[cfg["eval_set"]]
    ev = ev[has_input[ev]]
    if supervised.is_supervised(cfg):
        P = Z[ev][None]                                               # already x, y, z: no calibration, one draw
    else:
        P, _ = calibrate(Z, pos, split["train"], has_input, ev, cfg["calib"]["frac"], cfg["calib"]["draws"], device,
                         cfg["calib"].get("net"))
    diff = P - pos[ev][None]
    e3, e2, ez = np.linalg.norm(diff, axis=2), np.linalg.norm(diff[..., :2], axis=2), np.abs(diff[..., 2])
    m = lambda e, f: float(np.mean([f(x) for x in e]))                       # noqa: E731, mean over draws
    st = [loc_stats(x) for x in e3]
    met = dict(n=int(len(ev)), **{k: float(np.mean([s[k] for s in st])) for k in STATS},
               median_2d=m(e2, np.median), median_vert=m(ez, np.median),
               draws_median=[float(np.median(x)) for x in e3])
    met.update({k: v for k, v in chart_quality(Z[ev], pos[ev]).items() if k in ("tw", "ct", "ks")})
    return met, dict(ids=ev, e3d=e3, e2d=e2, ez=ez)


def load(scenario, cfg):
    """What fit and evaluate need: X, mask of the kept waypoints, positions, split, keep (the kept waypoints), cols (their
    columns in X), scale (a factor per source, or None), W_all.
    cfg "p_tx": transmit power of the received file (default 20 dBm); a list of powers: every source takes one of them at
    random (seed cfg "p_tx_seed", default 0), the same for all its waypoints ("p_choice" in the output: index in the list)."""
    p = cfg.get("p_tx", P_TX_DBM)
    if isinstance(p, (list, tuple)):
        parts = [load(scenario, dict(cfg, p_tx=float(x))) for x in p]
        seed = cfg.get("p_tx_seed", 0)
        choice = np.random.default_rng(seed).integers(len(p), size=len(parts[0]["pos"]))
        tag = f"{cfg['pipeline']}_{cfg.get('waypoints', 'all')}_" + "_".join(f"{k}{v}" for k, v in sorted(cfg["input"].items()))
        f = CACHE / f"{scenario}_Pmix{'-'.join(f'{float(x):g}' for x in p)}_s{seed}_{tag.rstrip('_')}.npy"
        X, mask, scale = mix([d["X"] for d in parts], [d["cols"] for d in parts], [d["mask"] for d in parts],
                             [d["scale"] for d in parts], choice, f)
        return dict(parts[0], X=X, mask=mask, scale=scale, cols=np.arange(mask.shape[1]), p_choice=choice)
    rec = load_received(scenario, p_tx_dbm=float(p))
    wp = cfg.get("waypoints", "all")
    keep = select(rec["q"], wp, scenario)                             # switched off waypoints: their rows are removed
    X, cols, scale = pipeline_modules(cfg["pipeline"])[0].build(rec, scenario, cfg["input"], keep=keep, name=wp)
    split = rec["split"]
    if cfg["eval_set"] == "test":                             # final model: train + val (80%)
        split = dict(split, train=split["trainval"])
    return dict(X=X, mask=rec["mask"][:, keep], pos=rec["pos"], split=split, keep=keep, cols=cols, scale=scale, W_all=rec["W"])


def save(out, met, err, Z, net):
    np.savez(out / "errors.npz", **err)
    np.savez(out / "chart.npz", Z=Z)
    torch.save(net.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(met, indent=2))


def run(scenario, name, cfg, out_root=ROOT / "results" / "charting"):
    p = cfg["pipeline"]
    out = Path(out_root) / scenario / p / name
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    (out / "config.json").write_text(json.dumps(dict(cfg, scenario=scenario, name=name), indent=2))
    d = load(scenario, cfg)
    mask, pos, split, keep = d["mask"], d["pos"], d["split"], d["keep"]
    wp = cfg.get("waypoints", "all")
    log(f"waypoints {wp}: {len(keep)} of {d['W_all']}")
    Z, net, info = fit(cfg, d["X"], mask, pos, split, log, keep=d["cols"], scale=d["scale"])
    met, err = evaluate(Z, pos, split, mask, cfg)
    err["keep"] = keep
    met.update(info, scenario=scenario, pipeline=p, name=name, eval_set=cfg["eval_set"], waypoints=wp, W=int(len(keep)))
    log(f"{scenario} {p}/{name} ({cfg['eval_set']}, {met['n']} sources): median {met['median']:.2f}  "
        f"p90 {met['p90']:.2f}  p95 {met['p95']:.2f}  RMSE {met['rmse']:.2f}  MAE {met['mae']:.2f} m  | 2D {met['median_2d']:.2f}  "
        f"vertical {met['median_vert']:.2f} m  | TW {met['tw']:.3f}  CT {met['ct']:.3f}  KS {met['ks']:.3f}"
        f"  | draws {', '.join(f'{x:.2f}' for x in met['draws_median'])}  | {info['train_s']:.0f} s")
    save(out, met, err, Z, net)
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, choices=PIPELINES)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default=None, help="JSON with the keys to change from configs/<pipeline>.json")
    ap.add_argument("--set", action="append", default=[], help="key.sub=value, repeatable")
    a = ap.parse_args()
    cfg = default_config(a.pipeline)
    if a.config:
        cfg = merge(cfg, json.loads(Path(a.config).read_text()))
    for s in a.set:
        k, v = s.split("=", 1)
        set_path(cfg, k, v)
    cfg["pipeline"] = a.pipeline
    run(a.scenario, a.name, cfg)


if __name__ == "__main__":
    main()

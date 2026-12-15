"""
Complexity of a network, for the study on the number of parameters:
    params      trainable parameters
    flops_max   operations to place one source in the chart when every waypoint is usable (worst case)
    flops_mean  the same with the mean number of usable waypoints of the scenario (the encoder works only on those)
    infer_ms    time to place one source in the chart, alone, every waypoint usable
One multiplication and one addition are 2 FLOP. Counted: convolutions, linear layers, GRU, LSTM and attention;
activations, normalisations and biases are left out, they are a small part.

profile() runs the PyTorch profiler on a few training steps and on the placement of one source, to see where the time
and the memory go: in the encoder of the waypoints (rows), in the head, in the backward pass, and whether the GPU waits.
Outputs in <out>/: tb/ (traces for TensorBoard, also readable in ui.perfetto.dev), train.txt and infer.txt (the 30
heaviest operations), summary.json (times per step and per part of the network, peak memory).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.charting.common.blocks import n_params


def macs(m, x, y):
    """Multiply and add operations of one layer, for its input x and output y."""
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return y.numel() * m.weight[0].numel()
    if isinstance(m, nn.Linear):
        return y.numel() * m.in_features
    if isinstance(m, (nn.GRU, nn.LSTM)):
        gates, h, dirs = (3 if isinstance(m, nn.GRU) else 4), m.hidden_size, 2 if m.bidirectional else 1
        per_step = sum(dirs * gates * h * ((m.input_size if k == 0 else dirs * h) + h) for k in range(m.num_layers))
        return x.shape[0] * x.shape[1] * per_step
    if isinstance(m, nn.MultiheadAttention):                          # 4 projections, scores and weighted sum
        b, t, d = x.shape
        return b * (4 * t * d * d + 2 * t * t * d)
    return 0


def flops(net, D, W, usable):
    """FLOP of one source with `usable` usable waypoints out of W."""
    total, dev = [0], next(net.parameters()).device
    hooks = [m.register_forward_hook(lambda m, x, y: total.__setitem__(0, total[0] + macs(m, x[0], y)))
             for m in net.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear, nn.GRU, nn.LSTM,
                                                      nn.MultiheadAttention))]
    mk = torch.zeros(1, W, device=dev)
    mk[:, :usable] = 1
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)                    # the fast path skips the hooks
    try:
        net.eval()
        with torch.no_grad():
            net(torch.zeros(1, W, D, device=dev), mk)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
        for h in hooks:
            h.remove()
    return 2 * total[0]


def calib_cost(cfg):
    """Parameters and FLOP of the small calibration network of a config (chart of odim numbers -> width -> x, y, z) for one
    source, with the same rules as flops (2 per multiply and add, biases and ReLU left out). Zero for the supervised
    reference, which has no calibration."""
    from src.charting.common import supervised
    from src.charting.common.calibrate import NET
    if supervised.is_supervised(cfg):
        return dict(params_calib=0, flops_calib=0, calib_width=0)
    d, w = cfg["model"]["odim"], dict(NET, **(cfg.get("calib", {}).get("net") or {}))["width"]
    return dict(params_calib=d * w + w + 3 * w + 3, flops_calib=2 * (d * w + 3 * w), calib_width=w)


def network_cost(cfg, D, W, mean_links):
    """params, flops_max and flops_mean of the network of a config (D numbers per row, W waypoints), the same of its
    calibration network (params_calib, flops_calib) and of the two together (params_total, flops_max_total,
    flops_mean_total)."""
    from src.charting.common.train import pipeline_modules
    m = cfg["model"]
    with torch.random.fork_rng():
        net = pipeline_modules(cfg["pipeline"])[1].Net(D, W, m["row"], m["head"], m["size"], m["odim"], dims=m.get("dims"))
    f1, fW = flops(net, D, W, 1), flops(net, D, W, W)
    per_row = (fW - f1) / max(W - 1, 1)                               # the cost is linear in the usable waypoints
    out = dict(params=n_params(net), flops_max=fW, flops_mean=f1 + per_row * (mean_links - 1), mean_links=mean_links)
    c = calib_cost(cfg)
    return dict(out, **c, params_total=out["params"] + c["params_calib"], flops_max_total=fW + c["flops_calib"],
                flops_mean_total=out["flops_mean"] + c["flops_calib"])


def inference_ms(net, D, W, device, n=50, warm=10):
    net.eval()
    x, mk = torch.randn(1, W, D, device=device), torch.ones(1, W, device=device)
    t = []
    with torch.no_grad():
        for _ in range(warm + n):
            t0 = time.perf_counter()
            net(x, mk)[0].cpu()                                       # the copy waits for the GPU
            t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t[warm:]))


PROFILE_STEPS = dict(wait=2, warmup=2, active=4)     # training steps: skipped (set up), warm up, recorded
PROFILE_INFER = dict(wait=5, warmup=5, active=20)    # the same for the placement of one source


class Parts:
    """The forward pass of each part of the network (its direct submodules: rows, head, fusion...): marked in the trace as
    part:<name>, and timed while `on` is set, with CUDA events on the GPU (the time of its kernels) and the clock on the
    CPU. The backward pass is not split by part: it is in the totals of the step."""

    def __init__(self, net, device):
        self.cuda, self.on, self.open, self.times, self.hooks = device == "cuda", False, {}, {}, []
        for name, m in net.named_children():
            if any(True for _ in m.parameters()):
                self.hooks.append(m.register_forward_pre_hook(lambda m, x, name=name: self.enter(name)))
                self.hooks.append(m.register_forward_hook(lambda m, x, y, name=name: self.exit(name)))

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def enter(self, name):
        rf = torch.profiler.record_function(f"part:{name}")
        rf.__enter__()
        self.open[name] = (rf, self.mark() if self.on else None)

    def exit(self, name):
        rf, t0 = self.open.pop(name)
        if t0 is not None:
            self.times.setdefault(name, []).append((t0, self.mark()))
        rf.__exit__(None, None, None)

    def ms(self, n):
        """Forward time of every part [ms] per step, over the n steps timed, then forget them."""
        if self.cuda:
            torch.cuda.synchronize()
        out = {k: sum(a.elapsed_time(b) if self.cuda else 1000 * (b - a) for a, b in v) / max(n, 1) for k, v in self.times.items()}
        self.times = {}
        return out

    def remove(self):
        for h in self.hooks:
            h.remove()


def _summary(prof, active, parts):
    """ms per step: wall time of a step (CPU side), time in which at least one GPU kernel or copy runs inside the recorded
    steps (union of their intervals, so overlaps and work left over after the last step are not counted twice), its share
    of the wall time, and the forward time of every part. Read from the events themselves: the trace also holds a GPU copy
    of every annotation, left out."""
    from torch.autograd import DeviceType
    ev = prof.events()
    steps = [e.time_range for e in ev if e.device_type == DeviceType.CPU and e.name.startswith("ProfilerStep")]
    if not steps:
        return dict(step_ms=float("nan"), gpu_busy_ms=float("nan"), gpu_busy=float("nan"), parts_ms=parts)
    t0, t1 = min(r.start for r in steps), max(r.end for r in steps)
    gpu = sorted((max(e.time_range.start, t0), min(e.time_range.end, t1)) for e in ev if e.device_type != DeviceType.CPU
                 and not e.name.startswith(("ProfilerStep", "part:")) and e.time_range.end > t0 and e.time_range.start < t1)
    busy, end = 0, t0
    for a, b in gpu:                                                  # union of the intervals
        if b > end:
            busy += b - max(a, end)
            end = b
    wall = t1 - t0
    return dict(step_ms=wall / 1000 / max(active, 1), gpu_busy_ms=busy / 1000 / max(active, 1),
                gpu_busy=busy / wall if wall > 0 and gpu else float("nan"), parts_ms=parts)


def _table(prof, device):
    return prof.key_averages().table(sort_by="self_device_time_total" if device == "cuda" else "self_cpu_time_total",
                                     row_limit=30)


def profile(cfg, data, out, device=None):
    """Profile of the network of cfg (data from train.load): PROFILE_STEPS training steps, then the placement of one
    source with every waypoint usable. The weights do not matter for the times, so the network is the one of these
    steps. Returns the summary, also written to <out>/summary.json."""
    from torch.profiler import ProfilerActivity, schedule, tensorboard_trace_handler

    from src.charting.common import train
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    opts = dict(activities=acts, record_shapes=True, profile_memory=True)
    cfg = train.merge(cfg, {"train": {"steps": sum(PROFILE_STEPS.values()) + 1}})
    log = train.Log(out / "log.txt")
    parts, first = [], PROFILE_STEPS["wait"] + PROFILE_STEPS["warmup"]
    last = first + PROFILE_STEPS["active"]

    def on_step(step, net):
        if not parts:                                                 # first step: the network exists now
            parts.append(Parts(net, device))
        parts[0].on = first <= step + 1 < last                        # time the forward of the next step if recorded
        prof.step()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(**opts, schedule=schedule(**PROFILE_STEPS, repeat=1),
                                on_trace_ready=tensorboard_trace_handler(str(out / "tb"), worker_name="train")) as prof:
        _, net, _ = train.fit(cfg, data["X"], data["mask"], data["pos"], data["split"], log, device, data["cols"],
                              scale=data["scale"], on_step=on_step)
    mem_train = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    (out / "train.txt").write_text(_table(prof, device))
    res = dict(train=dict(_summary(prof, PROFILE_STEPS["active"], parts[0].ms(PROFILE_STEPS["active"])),
                          batch=cfg["train"]["batch"], mem_gb=mem_train))

    W, D = data["mask"].shape[1], data["X"].shape[2]
    x, mk = torch.randn(1, W, D, device=device), torch.ones(1, W, device=device)
    net.eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.profiler.profile(**opts, schedule=schedule(**PROFILE_INFER, repeat=1),
                                                 on_trace_ready=tensorboard_trace_handler(str(out / "tb"), worker_name="infer")) as prof:
        first = PROFILE_INFER["wait"] + PROFILE_INFER["warmup"]
        for i in range(sum(PROFILE_INFER.values()) + 1):
            parts[0].on = first <= i < first + PROFILE_INFER["active"]
            net(x, mk)[0].cpu()                                       # the copy waits for the GPU
            prof.step()
    (out / "infer.txt").write_text(_table(prof, device))
    res["infer"] = dict(_summary(prof, PROFILE_INFER["active"], parts[0].ms(PROFILE_INFER["active"])),
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan"))
    for p in parts:
        p.remove()
    res.update(device=device, W=W, D=D)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    t, i = res["train"], res["infer"]
    log(f"profile: training step {t['step_ms']:.1f} ms (GPU busy {t['gpu_busy_ms']:.1f} ms), one source {i['step_ms']:.2f} ms; "
        "forward per part (ms per step): " + ", ".join(f"{k} {v:.2f}" for k, v in t["parts_ms"].items()))
    return res

"""
Complexity of a network, for the study on the number of parameters:
    params      trainable parameters
    flops_max   operations to place one source in the chart when every waypoint is usable (worst case)
    flops_mean  the same with the mean number of usable waypoints of the scenario (the encoder works only on those)
    infer_ms    time to place one source in the chart, alone, every waypoint usable
One multiplication and one addition are 2 FLOP. Counted: convolutions, linear layers, GRU, LSTM and attention;
activations, normalisations and biases are left out, they are a small part.
"""
import time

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


def network_cost(cfg, D, W, mean_links):
    """params, flops_max and flops_mean of the network of a config (D numbers per row, W waypoints)."""
    from src.charting.common.train import pipeline_modules
    m = cfg["model"]
    with torch.random.fork_rng():
        net = pipeline_modules(cfg["pipeline"])[1].Net(D, W, m["row"], m["head"], m["size"], m["odim"], dims=m.get("dims"))
    f1, fW = flops(net, D, W, 1), flops(net, D, W, W)
    per_row = (fW - f1) / max(W - 1, 1)                               # the cost is linear in the usable waypoints
    return dict(params=n_params(net), flops_max=fW, flops_mean=f1 + per_row * (mean_links - 1), mean_links=mean_links)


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

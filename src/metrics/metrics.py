"""
Localization and chart metrics, the same for MUSIC and channel charting
(system model, section 14).

Localization, per source: 3D, horizontal 2D, absolute and signed vertical error.
Over the sources (loc_stats, the same five for MUSIC and channel charting): median,
90th and 95th percentile, RMSE and MAE (mean of the error), plus the number of
sources localized. The bootstrap gives the 95% interval of the median 3D error, and the
paired bootstrap tells whether two methods differ on the same sources.

Chart quality: trustworthiness (TW), continuity (CT) and Kruskal stress (KS)
between the chart points and the true offsets drone minus source, the physical
space the chart is meant to preserve.
"""
import numpy as np

N_BOOT = 2000


# --------------------------------------------------------------------------- #
# Localization
# --------------------------------------------------------------------------- #
def errors(est, true):
    """(N, 3) estimated and true positions -> dict of per source errors [m]."""
    diff = np.asarray(est, float) - np.asarray(true, float)
    return dict(e3d=np.linalg.norm(diff, axis=1), e2d=np.linalg.norm(diff[:, :2], axis=1),
                ez=np.abs(diff[:, 2]), ez_signed=diff[:, 2])


STATS = ("median", "p90", "p95", "rmse", "mae")


def loc_stats(e):
    """Median, p90, p95, RMSE and MAE of the errors e [m] (NaN, not localized, left out)."""
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {k: float("nan") for k in STATS}
    return dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)), p95=float(np.percentile(e, 95)),
                rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(e)))


def summary(err, n_total=None):
    """loc_stats of each error, plus the signed vertical median."""
    out = {}
    for k in ("e3d", "e2d", "ez"):
        out[k] = loc_stats(err[k])
    out["ez_signed_median"] = float(np.median(err["ez_signed"]))
    out["localized"] = int(len(err["e3d"]))
    if n_total is not None:
        out["n_total"] = int(n_total)
    return out


def cdf(e):
    """Sorted errors and empirical cumulative probability, for plots."""
    e = np.sort(np.asarray(e, float))
    return e, np.arange(1, len(e) + 1) / len(e)


# --------------------------------------------------------------------------- #
# Significance
# --------------------------------------------------------------------------- #
def bootstrap_median_ci(e, seed=0, n_boot=N_BOOT):
    """95% interval of the median of e, resampling the sources with replacement."""
    rng = np.random.default_rng(seed)
    e = np.asarray(e, float)
    m = np.median(e[rng.integers(0, len(e), (n_boot, len(e)))], axis=1)
    return tuple(float(x) for x in np.percentile(m, [2.5, 97.5]))


def paired_bootstrap(e_a, e_b, seed=0, n_boot=N_BOOT, alpha=0.05):
    """Median of e_a minus median of e_b on the same resampled sources: estimate and interval (95% with alpha 0.05).
    If the interval does not contain zero the two methods differ significantly."""
    rng = np.random.default_rng(seed)
    e_a, e_b = np.asarray(e_a, float), np.asarray(e_b, float)
    idx = rng.integers(0, len(e_a), (n_boot, len(e_a)))
    diff = np.median(e_a[idx], axis=1) - np.median(e_b[idx], axis=1)
    return float(np.median(e_a) - np.median(e_b)), tuple(float(x) for x in np.percentile(diff, [50 * alpha, 100 - 50 * alpha]))


# --------------------------------------------------------------------------- #
# Chart quality
# --------------------------------------------------------------------------- #
def chart_quality(z, r, k_frac=0.05, n_max=2000, seed=0):
    """Trustworthiness, continuity and Kruskal stress of a chart.
    z: chart points (N, d); r: true offsets drone minus source (N, 3), the physical space.
    K = k_frac * N neighbours, as in the charting literature. Above n_max points a random
    subset is used, since the pairwise distances grow as N^2."""
    z, r = np.asarray(z, float), np.asarray(r, float)
    if len(z) > n_max:
        idx = np.random.default_rng(seed).choice(len(z), n_max, replace=False)
        z, r = z[idx], r[idx]
    n = len(z)
    k = max(1, int(round(k_frac * n)))
    D = np.linalg.norm(r[:, None] - r[None], axis=-1)
    Dh = np.linalg.norm(z[:, None] - z[None], axis=-1)

    iu = np.triu_indices(n, 1)
    d, dh = D[iu], Dh[iu]
    beta = np.sum(d * dh) / np.sum(dh ** 2)                    # best scale of the chart distances
    ks = float(np.sqrt(np.sum((d - beta * dh) ** 2) / np.sum(d ** 2)))

    np.fill_diagonal(D, np.inf)
    np.fill_diagonal(Dh, np.inf)
    rank = np.argsort(np.argsort(D, axis=1), axis=1) + 1        # 1 = nearest neighbour
    rank_h = np.argsort(np.argsort(Dh, axis=1), axis=1) + 1
    nn, nn_h = rank <= k, rank_h <= k
    g = 2.0 / (n * k * (2 * n - 3 * k - 1))
    tw = float(1 - g * np.sum((rank - k)[nn_h & ~nn]))         # false neighbours in the chart
    ct = float(1 - g * np.sum((rank_h - k)[nn & ~nn_h]))       # true neighbours torn apart
    return dict(tw=tw, ct=ct, ks=ks, k=k, n=n)
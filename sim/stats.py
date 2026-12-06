"""
stats.py -- Statistics for the Monte-Carlo study.

An earlier iteration reported mean +/- 1 standard deviation. A standard
deviation describes the spread of the realizations, not the uncertainty in the
mean, and it supports no inferential claim at all. Two changes are made here.

1. Uncertainty in a reported mean is given as a bootstrap 95 percent confidence
   interval, which makes no normality assumption.

2. Comparisons between methods are PAIRED. Every method is evaluated on the same
   channel realizations, so the per-seed difference removes the realization
   variance, which is much larger than the between-method difference. A claim of
   the form "method A beats method B" is then supported by a confidence interval
   on the paired difference and by a Wilcoxon signed-rank test, rather than by
   the visual separation of two error bands.

The distinction matters here: two mean curves with overlapping +/- 1 sigma bands
can still differ with overwhelming significance once paired, and conversely two
apparently separated curves can fail to differ if the pairing is ignored.
"""

import numpy as np

try:
    from scipy.stats import wilcoxon as _wilcoxon
    _HAVE_SCIPY = True
except Exception:                                    # pragma: no cover
    _HAVE_SCIPY = False


def bootstrap_ci(x, axis=0, n_boot=10000, alpha=0.05, seed=0):
    """
    Percentile bootstrap confidence interval for the mean.

    Parameters
    ----------
    x     : ndarray, realizations along `axis`
    alpha : 1 - confidence level (0.05 gives a 95 percent interval)

    Returns
    -------
    mean, lo, hi : ndarrays with `axis` removed
    """
    x = np.asarray(x, dtype=float)
    x = np.moveaxis(x, axis, 0)
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.nanmean(x[idx], axis=1)
    lo = np.nanpercentile(boots, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(boots, 100 * (1 - alpha / 2), axis=0)
    return np.nanmean(x, axis=0), lo, hi


def paired_diff(a, b, axis=0, n_boot=10000, alpha=0.05, seed=0):
    """
    Paired comparison of `a` against `b` over matched realizations.

    Returns a dict with the mean paired difference, its bootstrap interval, the
    fraction of realizations in which `a` exceeds `b`, and the Wilcoxon
    signed-rank p-value when scipy is available.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired comparison needs matched shapes, got {a.shape} and {b.shape}")
    d = a - b
    mean, lo, hi = bootstrap_ci(d, axis=axis, n_boot=n_boot, alpha=alpha, seed=seed)
    dm = np.moveaxis(d, axis, 0)
    win = np.mean(dm > 0, axis=0)

    p = None
    if _HAVE_SCIPY:
        flat = dm.reshape(dm.shape[0], -1)
        p = np.empty(flat.shape[1])
        for j in range(flat.shape[1]):
            col = flat[:, j]
            col = col[np.isfinite(col)]
            if col.size < 2 or np.allclose(col, 0.0):
                p[j] = np.nan
            else:
                try:
                    p[j] = _wilcoxon(col, zero_method="wilcox").pvalue
                except ValueError:
                    p[j] = np.nan
        p = p.reshape(dm.shape[1:]) if dm.ndim > 1 else p.item()
    return {"mean": mean, "lo": lo, "hi": hi, "win_frac": win, "pvalue": p}


def summarize(x, axis=0, **kw):
    """mean, lo, hi, std packaged for storage in an npz."""
    m, lo, hi = bootstrap_ci(x, axis=axis, **kw)
    return {"mean": m, "ci_lo": lo, "ci_hi": hi,
            "std": np.nanstd(np.moveaxis(np.asarray(x, float), axis, 0), axis=0)}


def dominance_test(rate_a, sens_a, rate_b, sens_b, alpha=0.05):
    """
    Test whether design A dominates design B over matched realizations.

    Dominance in the Pareto sense requires A to be no worse in both utilities and
    strictly better in one. Per realization this is a deterministic check; the
    reported quantity is the fraction of realizations in which it holds, with a
    Clopper-Pearson style bootstrap interval on that fraction.
    """
    ge = (rate_a >= rate_b) & (sens_a >= sens_b)
    gt = (rate_a > rate_b) | (sens_a > sens_b)
    dom = np.asarray(ge & gt, dtype=float)
    m, lo, hi = bootstrap_ci(dom, axis=0)
    return {"frac": m, "lo": lo, "hi": hi}

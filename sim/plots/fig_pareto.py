"""fig_pareto.py -- Main Pareto-frontier figure (sum-rate vs sensing utility)."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def _fetch(data, key, default=None):
    if key + "_mean" in data.files:
        return np.asarray(data[key + "_mean"])
    if key in data.files:
        return np.asarray(data[key])
    return default


def main(data_path=None, fig_name="fig_pareto", title=None):
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if data_path is None:
        data_path = os.path.join(script_dir, "..", "results", "pareto_frontier.npz")
    data = np.load(data_path, allow_pickle=True)

    sensing_proposed = _fetch(data, "sensing_proposed")
    rate_proposed    = _fetch(data, "rate_proposed")
    sensing_heur     = _fetch(data, "sensing_heuristic")
    rate_heur        = _fetch(data, "rate_heuristic")
    sensing_ts       = _fetch(data, "sensing_ts")
    rate_ts          = _fetch(data, "rate_ts")
    rate_co          = _fetch(data, "rate_commonly")
    sensing_co       = _fetch(data, "sensing_commonly")
    rate_so          = _fetch(data, "rate_senseonly")
    sensing_so       = _fetch(data, "sensing_senseonly")

    rp_std = data.get("rate_proposed_std", None)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    # Proposed with error band
    # Prefer a bootstrap confidence interval on the mean over a +/- 1 sigma
    # spread: the latter describes dispersion of realizations and supports no
    # inferential claim about the curve's location.
    ci_lo = data.get("rate_proposed_ci_lo", None)
    ci_hi = data.get("rate_proposed_ci_hi", None)
    if ci_lo is not None and ci_hi is not None:
        ax.fill_between(sensing_proposed, np.asarray(ci_lo), np.asarray(ci_hi),
                        color=PALETTE["red"], alpha=0.18, linewidth=0, label=None)
    elif rp_std is not None and np.any(rp_std > 0):
        ax.fill_between(sensing_proposed,
                        rate_proposed - rp_std,
                        rate_proposed + rp_std,
                        color=PALETTE["red"], alpha=0.15, linewidth=0,
                        label=None)
    ax.plot(sensing_proposed, rate_proposed,
            "-", color=PALETTE["red"], linewidth=1.8,
            marker="o", markevery=2, markerfacecolor="white",
            markeredgewidth=1.1, label="Proposed SCA-WMMSE", zorder=6)

    # Outer bound.  Prefer the linearization-free convex bound of
    # sim/sdr_tight.py when it has been computed; fall back to the tangent
    # bound otherwise.  Both are scalar bounds on eta*U_com + (1-eta)*U_sen, so
    # the same supporting-half-plane envelope applies to either.
    import os as _os
    # The bound file must match the channel model of `data_path`.  Using
    # sdr_tight.npz for the DeepMIMO figure would draw the synthetic-channel
    # bound on a ray-traced plot.
    _is_dm = "deepmimo" in _os.path.basename(data_path).lower()
    _tight_f = _os.path.join(_os.path.dirname(_os.path.abspath(data_path)),
                             "sdr_tight_deepmimo.npz" if _is_dm else "sdr_tight.npz")
    sdr_obj = data.get("sdr_objective_mean", None)
    eta_grid = data.get("eta_values", None)
    bound_label = "SDR outer bound (tangent)"
    if _os.path.exists(_tight_f):
        _t = np.load(_tight_f, allow_pickle=True)
        # Use only points whose bound was certified by an interior-point
        # solve and actually bounds; a first-order primal value that falls
        # below the achievable objective certifies nothing.
        _key = "tight_certified" if "tight_certified" in _t.files else "tight"
        _tv = np.nanmean(_t[_key], axis=0)
        _te = np.asarray(_t["eta"])
        if eta_grid is None or len(_te) == len(np.asarray(eta_grid)):
            sdr_obj, eta_grid = _tv, _te
            bound_label = "Convex outer bound"
            print(f"  using tight bound from {_os.path.basename(_tight_f)} "
                  f"(N={_t['tight'].shape[0]} realizations)")
    if sdr_obj is not None and eta_grid is not None and np.any(np.isfinite(sdr_obj)):
        s_lo = float(sensing_proposed.min()) - 1.0
        s_hi = float(sensing_proposed.max()) + 1.0
        S = np.linspace(s_lo, s_hi, 250)
        R_env = np.full_like(S, +np.inf)
        for e, v in zip(eta_grid, sdr_obj):
            if not np.isfinite(v) or e <= 1e-3:
                continue
            R_env = np.minimum(R_env, (v - (1 - e) * S) / e)
        from numpy import interp
        # sensing_proposed DECREASES with eta and np.interp requires increasing
        # x; interpolating the raw arrays returns nonsense and truncates the
        # envelope at the wrong abscissa, hiding a valid part of the bound.
        _o = np.argsort(sensing_proposed)
        _xs, _ys = np.asarray(sensing_proposed)[_o], np.asarray(rate_proposed)[_o]
        R_prop_at_S = interp(S, _xs, _ys, left=_ys[0], right=_ys[-1])
        r_cap = 1.4 * float(np.max(rate_proposed)) + 3.0
        mask = (R_env >= R_prop_at_S) & np.isfinite(R_env) & (R_env < r_cap)
        if mask.any():
            ax.plot(S[mask], R_env[mask], "--", color=PALETTE["blue"],
                    linewidth=1.3, label=bound_label)

    # Heuristic split
    if sensing_heur is not None and rate_heur is not None:
        ax.plot(sensing_heur, rate_heur, "-", color=PALETTE["green"],
                marker="^", markevery=2, markerfacecolor="white",
                markeredgewidth=1.0, label="Heuristic split")

    # Time-sharing
    if sensing_ts is not None and rate_ts is not None:
        ax.plot(sensing_ts, rate_ts, ":", color=PALETTE["purple"],
                linewidth=1.2, marker="d", markevery=4, markerfacecolor="white",
                markeredgewidth=0.8, label="Time-sharing")

    # RZF + sensing-steering baseline (optional; merged from old fig_baseline_rzf).
    # rzf_baseline.npz is computed on synthetic channels only, so it must not be
    # drawn on the ray-traced figure.
    rzf_path = os.path.join(script_dir, "..", "results", "rzf_baseline.npz")
    if os.path.exists(rzf_path) and not _is_dm:
        rzf = np.load(rzf_path, allow_pickle=True)
        s_rzf = _fetch(rzf, "sensing_rzf")
        r_rzf = _fetch(rzf, "rate_rzf")
        if s_rzf is not None and r_rzf is not None:
            order = np.argsort(s_rzf)
            ax.plot(s_rzf[order], r_rzf[order], "--", color=PALETTE["yellow"],
                    linewidth=1.4, marker="v", markevery=2,
                    markerfacecolor="white", markeredgewidth=0.9,
                    label="RZF + sensing steering")

    # Extreme points
    if rate_co is not None and sensing_co is not None:
        ax.plot(sensing_co, rate_co, "P", color=PALETTE["orange"],
                markersize=9, markeredgewidth=0.8, markeredgecolor="white",
                label="Comm-only", zorder=7)
    if rate_so is not None and sensing_so is not None:
        ax.plot(sensing_so, rate_so, "*", color=PALETTE["cyan"],
                markersize=11, markeredgewidth=0.7, markeredgecolor="0.1",
                label="Sense-only", zorder=7)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")

    N_MC = int(data["N_MC"]) if "N_MC" in data.files else None
    if N_MC is not None:
        ax.text(0.97, 0.03, rf"$N_{{\mathrm{{MC}}}}={N_MC}$",
                transform=ax.transAxes, fontsize=7.5, color="0.3",
                ha="right", va="bottom")

    if title:
        ax.set_title(title)
    add_legend(ax, loc="lower left", framealpha=0.25)

    fig.tight_layout(pad=0.3)
    save_figure(fig, fig_name)
    import matplotlib.pyplot as plt
    plt.close(fig)


if __name__ == "__main__":
    main()

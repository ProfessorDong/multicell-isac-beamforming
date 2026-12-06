"""
compare_fim_impact.py -- Quantify how the corrected sensing FIM changes results.

Runs the proximal SCA-WMMSE algorithm over an eta sweep twice on IDENTICAL
seeds and channel realizations:

  legacy    : the FIM expressions of an earlier iteration of the code
              (uncentered array; monostatic TX-derivative only;
               bistatic receive-angle only)
  corrected : the exact FIM (centered array; both derivative terms; both
              transmit- and receive-side geometry blocks)

Reports, per eta, the communication sum rate, the sensing utility log det J,
and the per-target position RMSE bound, plus the aggregated transmit
beampattern used by Fig. 3.

Note that log det J is NOT comparable across the two models (different
definition of J), so the meaningful comparisons are:
  * the achieved sum rate at matched sensing operating points,
  * the position RMSE bound, which IS a physical quantity and is evaluated
    under the corrected (exact) FIM for BOTH beamformer sets.

Run with:  python -m sim.compare_fim_impact
"""

import importlib.util
import os
import pathlib
import sys

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
# A copy of the earlier run_gpu.py, which is not distributed here.
_LEGACY = pathlib.Path(os.environ.get("ISAC_LEGACY_RUN_GPU", _ROOT / "legacy" / "run_gpu.py"))


def _load_legacy():
    spec = importlib.util.spec_from_file_location("run_gpu_legacy", _LEGACY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_gpu_legacy"] = mod
    spec.loader.exec_module(mod)
    return mod


def _crb_rmse_under(sys_eval, w):
    """Per-target position RMSE bound under sys_eval's FIM model."""
    J = sys_eval.compute_fim(w)
    J_inv = torch.linalg.inv(J)
    out = []
    for q in range(sys_eval.Q):
        i = 2 * q
        out.append(float(torch.sqrt(torch.trace(J_inv[i:i + 2, i:i + 2])).real))
    return out


def beampattern(sys_obj, w, b=0, n_ang=361):
    """Aggregated transmit beampattern P_b(theta) in dB, normalized to peak."""
    from sim.run_gpu import steering_vector as sv
    angs = np.linspace(-np.pi / 2, np.pi / 2, n_ang)
    R = torch.zeros(sys_obj.M, sys_obj.M, dtype=w[b][0].dtype, device=w[b][0].device)
    for k in range(sys_obj.K):
        R = R + torch.outer(w[b][k], w[b][k].conj())
    p = []
    for th in angs:
        a = sv(sys_obj.M, float(th))
        p.append(float(torch.real(a.conj() @ R @ a)))
    p = np.asarray(p)
    return angs, 10 * np.log10(p / p.max() + 1e-16)


def main(seed=42, etas=(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)):
    from sim.run_gpu import ISACSystem as NewSystem
    legacy = _load_legacy()

    kw = dict(B=2, M=16, K_per_cell=4, Q=2, seed=seed, isd=500.0, rho=0.1)
    s_new = NewSystem(**kw)
    s_old = legacy.ISACSystem(**kw)

    # Same channel realization for both (regenerate from the same seed).
    print(f"seed={seed}  B={kw['B']} M={kw['M']} K_b={kw['K_per_cell']} Q={kw['Q']}")
    print("\nsanity: target AoAs (deg)")
    print("  corrected:", np.round(np.degrees(s_new.phi), 2).tolist())
    print("  legacy   :", np.round(np.degrees(s_old.phi), 2).tolist())

    rows = []
    store = {}
    for eta in etas:
        w_new, _ = s_new.proximal_sca_wmmse(eta=eta)
        w_old, _ = s_old.proximal_sca_wmmse(eta=eta)

        r_new = float(s_new.compute_sum_rate(w_new))
        r_old = float(s_old.compute_sum_rate(w_old))

        # Physical comparison: evaluate BOTH beamformer sets under the exact
        # (corrected) FIM, so the RMSE numbers are on the same footing.
        rmse_new = _crb_rmse_under(s_new, w_new)
        rmse_old = _crb_rmse_under(s_new, w_old)

        rows.append((eta, r_new, r_old, float(np.mean(rmse_new)),
                     float(np.mean(rmse_old))))
        store[eta] = (w_new, w_old)

    print("\n" + "=" * 88)
    print(f"{'eta':>5} | {'rate(corr)':>11} {'rate(legacy)':>13} | "
          f"{'RMSE corr [m]':>14} {'RMSE legacy-bf [m]':>19}")
    print("-" * 88)
    for e, rn, ro, mn, mo in rows:
        print(f"{e:>5.2f} | {rn:>11.3f} {ro:>13.3f} | {mn:>14.4g} {mo:>19.4g}")
    print("=" * 88)
    print("rate in bit/s/Hz. RMSE columns: position RMSE bound under the EXACT FIM,")
    print("for beamformers designed with the corrected model vs. the legacy model.")

    # Beampattern at a sensing-heavy operating point
    w_new, w_old = store[min(etas)]
    angs, p_new = beampattern(s_new, w_new)
    _, p_old = beampattern(s_new, w_old)
    tgt_deg = np.degrees(s_new.phi[0])
    print(f"\nBeampattern at eta={min(etas)} (BS 0), target AoAs "
          f"{np.round(tgt_deg, 1).tolist()} deg")
    for td in tgt_deg:
        i = int(np.argmin(np.abs(np.degrees(angs) - td)))
        print(f"  gain at target {td:7.2f} deg :  corrected {p_new[i]:7.2f} dB   "
              f"legacy {p_old[i]:7.2f} dB")
    i_pk_new = int(np.argmax(p_new))
    i_pk_old = int(np.argmax(p_old))
    print(f"  peak direction            :  corrected "
          f"{np.degrees(angs[i_pk_new]):7.2f} deg   legacy "
          f"{np.degrees(angs[i_pk_old]):7.2f} deg")

    out = _ROOT / "sim" / "results" / f"fim_impact_seed{seed}.npz"
    np.savez(out, rows=np.array(rows), angs=angs, p_new=p_new, p_old=p_old,
             tgt_deg=tgt_deg)
    print(f"\nsaved -> {out}")
    return rows


if __name__ == "__main__":
    main()

"""
timeshare.py -- Correct time-sharing baseline.

An earlier iteration drew the time-sharing baseline as

    rate(tau)  = tau * R_commonly
    U_sen(tau) = (1 - tau) * U_sen_senseonly                      (WRONG)

The rate part is right, because throughput is linear in the time fraction. The
sensing part is not. Fisher information adds linearly over observation time, so
what scales with (1 - tau) is the information MATRIX, not its log-determinant.
Since U_sen is negative here, scaling it by (1 - tau) drives it toward zero as
tau -> 1 and the curve claims a sensing utility far above anything achievable;
the baseline then spuriously dominates the proposed design.

The correct construction keeps the prior intact, because prior information does
not scale with the sensing dwell time, and scales only the measurement part:

    U_sen(tau) = log det( J_prior
                          + tau       * (J_commonly  - J_prior)
                          + (1 - tau) * (J_senseonly - J_prior) ).

Both phases contribute. During the communication slot the array still radiates
and still illuminates the targets, so the communication-only design accrues
Fisher information too; only the PRIOR is independent of the dwell split. At
tau = 1 this returns log det J_commonly, not log det J_prior. Attributing zero
sensing information to the communication phase understates the baseline at high
tau and would flatter the proposed design.

Run with:  python -m sim.timeshare --n_mc 1000 --workers 16
"""

import argparse
import os

import numpy as np


def _worker(args):
    s0, cnt = args
    import torch
    from sim.run_gpu import ISACSystem
    out_Jso, out_Jco, out_R = [], [], []
    for seed in range(s0, s0 + cnt):
        s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1,
                       max_iter=50)
        w_so, _ = s.proximal_sca_wmmse(eta=0.0)
        out_Jso.append(s.compute_fim(w_so).detach().cpu().numpy())
        w_co, _ = s.proximal_sca_wmmse(eta=1.0)
        out_Jco.append(s.compute_fim(w_co).detach().cpu().numpy())
        out_R.append(float(s.compute_sum_rate(w_co)))
    return np.array(out_Jso), np.array(out_Jco), np.array(out_R)


def timeshare_curve(J_so, R_co, prior_sigma_p, n_tau=21, J_co=None):
    """
    Time-sharing frontier, averaged over realizations.

    J_so : (N, 2Q, 2Q) sense-only FIM per realization, prior included
    J_co : (N, 2Q, 2Q) comm-only  FIM per realization, prior included.  If None,
           the communication phase is treated as contributing no sensing
           information, which UNDERSTATES the baseline; pass it whenever available.
    R_co : (N,)        comm-only sum rate per realization
    """
    N, d, _ = J_so.shape
    Jp = np.eye(d) / float(prior_sigma_p) ** 2
    tau = np.linspace(0.0, 1.0, n_tau)
    rate = np.zeros((N, n_tau))
    sens = np.zeros((N, n_tau))
    for i in range(N):
        meas_so = J_so[i] - Jp
        meas_co = (J_co[i] - Jp) if J_co is not None else np.zeros_like(meas_so)
        for t, tv in enumerate(tau):
            rate[i, t] = tv * R_co[i]
            sens[i, t] = np.linalg.slogdet(
                Jp + tv * meas_co + (1.0 - tv) * meas_so)[1]
    return tau, rate, sens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=str, default="timeshare")
    a = ap.parse_args()

    os.environ.setdefault("ISAC_DEVICE", "cpu")
    from multiprocessing import Pool
    from sim.config import ISACConfig

    base, rem = divmod(a.n_mc, a.workers)
    plan, s0 = [], 0
    for i in range(a.workers):
        c = base + (1 if i < rem else 0)
        if c:
            plan.append((s0, c))
            s0 += c

    with Pool(a.workers) as pool:
        parts = pool.map(_worker, plan)
    J_so = np.concatenate([p[0] for p in parts], axis=0)
    J_co = np.concatenate([p[1] for p in parts], axis=0)
    R_co = np.concatenate([p[2] for p in parts], axis=0)

    sp = ISACConfig().prior_sigma_p
    tau, rate, sens = timeshare_curve(J_so, R_co, sp, J_co=J_co)

    from sim.stats import bootstrap_ci
    rm, rlo, rhi = bootstrap_ci(rate, axis=0)
    sm, slo, shi = bootstrap_ci(sens, axis=0)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                       a.out + ".npz")
    np.savez(out, tau=tau, raw_J_so=J_so, raw_J_co=J_co, raw_R_co=R_co,
             rate_ts=rm, rate_ts_ci_lo=rlo, rate_ts_ci_hi=rhi,
             sensing_ts=sm, sensing_ts_ci_lo=slo, sensing_ts_ci_hi=shi,
             prior_sigma_p=sp, N_MC=len(R_co))

    print(f"N = {len(R_co)}   prior_sigma_p = {sp} m")
    print(f"log det J_prior = "
          f"{np.linalg.slogdet(np.eye(J_so.shape[1])/sp**2)[1]:.4f}  "
          f"(NOT the tau = 1 limit; that is log det J_commonly)")
    print(f"\n{'tau':>5} {'rate':>9} {'U_sen':>10}")
    for t in range(0, len(tau), 4):
        print(f"{tau[t]:>5.2f} {rm[t]:>9.3f} {sm[t]:>10.3f}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()

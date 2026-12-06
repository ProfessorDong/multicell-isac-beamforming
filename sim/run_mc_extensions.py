#!/usr/bin/env python3
"""
run_mc_extensions.py -- Days 4/5/6 extensions:
  D4  extra SOTA-style baseline (RZF + sensing-null steering)
  D5  eta- vs epsilon-sweep overlay (direct constrained scan via lambda-bisection)
  D6  trace(J^-1) metric robustness (re-evaluate Pareto with A-optimal metric)

Builds on run_mc.py / run_gpu.py infrastructure.
"""

import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_gpu import ISACSystem, device, cdtype  # noqa

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ---------------------------------------------------------------------------
# D4: RZF + sensing-null steering baseline
# ---------------------------------------------------------------------------
def rzf_sensing_baseline(sys_obj, gamma_mix):
    """Regularised zero-forcing communication beamformers blended with
    sensing steering vectors by mixing coefficient gamma_mix in [0, 1].
    gamma_mix=0  -> pure RZF communication
    gamma_mix=1  -> pure sensing (monostatic steering towards targets)
    """
    B, M, K, Q = sys_obj.B, sys_obj.M, sys_obj.K, sys_obj.Q
    P = sys_obj.P
    sigma2 = sys_obj.sigma2

    w = {}
    for b in range(B):
        # Stack serving-user channels for cell b
        H_serv = torch.stack([sys_obj.h[b][b * K + k] for k in range(K)], dim=1)  # (M, K)
        # Regularised pseudo-inverse: (H H^H + alpha I)^{-1} H
        reg = (sigma2 * K / P)
        HhH = H_serv @ H_serv.conj().T
        A_inv = torch.linalg.inv(HhH + reg * torch.eye(M, device=device, dtype=cdtype))
        w_rzf = A_inv @ H_serv  # (M, K); columns are RZF beamformers
        # Build sensing steering beamformer (sum of derivative-direction vectors)
        w_sens_dir = torch.zeros(M, device=device, dtype=cdtype)
        for q in range(Q):
            da = sys_obj.da_vecs[b][q]
            w_sens_dir = w_sens_dir + da / (torch.norm(da) + 1e-12)
        w_sens_dir = w_sens_dir / (torch.norm(w_sens_dir) + 1e-12)

        # Mix
        w[b] = {}
        for k in range(K):
            w_comm = w_rzf[:, k]
            w_comm = w_comm / (torch.norm(w_comm) + 1e-12)
            mix = (1.0 - gamma_mix) * w_comm + gamma_mix * w_sens_dir
            w[b][k] = mix * np.sqrt(P / K)
        # Project onto per-BS power budget
        total = sum(torch.norm(w[b][k]).item() ** 2 for k in range(K))
        if total > P:
            scale = np.sqrt(P / total)
            for k in range(K):
                w[b][k] = w[b][k] * scale
    return w


def exp_d4_rzf_baseline(N_MC=50, n_gamma=11):
    print("\n" + "=" * 70)
    print(f"EXP D4  RZF + sensing-null steering  (N_MC={N_MC})")
    print("=" * 70)
    gammas = np.linspace(0.0, 1.0, n_gamma)
    R = np.zeros((n_gamma, N_MC))
    S = np.zeros_like(R)
    t0 = time.time()
    for seed in range(N_MC):
        sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                             P_dBm=40.0, max_iter=1)
        for i, g in enumerate(gammas):
            w = rzf_sensing_baseline(sys_obj, g)
            R[i, seed] = sys_obj.compute_sum_rate(w)
            s_val, _ = sys_obj.sensing_utility(w, mode="both")
            S[i, seed] = s_val
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed + 1}/{N_MC}  ({time.time() - t0:.1f}s)")
    np.savez(os.path.join(RESULTS_DIR, "rzf_baseline.npz"),
             gamma_values=gammas,
             rate_rzf_mean=R.mean(-1), rate_rzf_std=R.std(-1),
             sensing_rzf_mean=S.mean(-1), sensing_rzf_std=S.std(-1),
             N_MC=N_MC)


# ---------------------------------------------------------------------------
# D5: eta-sweep vs epsilon-sweep overlay
# ---------------------------------------------------------------------------
def epsilon_sweep(sys_obj, eps_values, max_iter=40, verbose=False):
    """For each target sensing level eps, find lambda via bisection such
    that U_sen(w^*(lambda)) ~ eps, where w^*(lambda) is the proposed
    algorithm's output at eta = 1/(1+lambda).
    """
    def solve_at_lam(lam):
        eta = 1.0 / (1.0 + lam)
        w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=max_iter)
        return hist["comm_utility"][-1], hist["sens_utility"][-1]

    # Find lam range that brackets each target eps
    results_r = np.zeros(len(eps_values))
    results_s = np.zeros(len(eps_values))
    for i, eps in enumerate(eps_values):
        lam_lo, lam_hi = 0.0, 100.0
        # Check bounds
        r_lo, s_lo = solve_at_lam(lam_lo)  # eta=1, low sensing
        if s_lo >= eps:
            results_r[i], results_s[i] = r_lo, s_lo
            continue
        r_hi, s_hi = solve_at_lam(lam_hi)
        # Expand if needed
        attempts = 0
        while s_hi < eps and attempts < 6:
            lam_hi *= 10.0
            r_hi, s_hi = solve_at_lam(lam_hi)
            attempts += 1
        # Bisect
        for _ in range(12):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            r_mid, s_mid = solve_at_lam(lam_mid)
            if s_mid < eps:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
            if lam_hi - lam_lo < 1e-3:
                break
        r_final, s_final = solve_at_lam(lam_hi)
        results_r[i] = r_final
        results_s[i] = s_final
    return results_r, results_s


def exp_d5_eps_sweep(N_MC=20, n_eps=7):
    print("\n" + "=" * 70)
    print(f"EXP D5  eps-constraint sweep  (N_MC={N_MC}, n_eps={n_eps})")
    print("=" * 70)
    # Target eps range from the 100-MC pareto data
    try:
        pf = np.load(os.path.join(RESULTS_DIR, "pareto_frontier.npz"), allow_pickle=True)
        s_mean = pf["sensing_proposed_mean"]
        eps_values = np.linspace(s_mean.min() + 0.3, s_mean.max() - 0.3, n_eps)
    except Exception:
        eps_values = np.linspace(-13.0, -3.5, n_eps)

    R = np.zeros((n_eps, N_MC))
    S = np.zeros_like(R)
    t0 = time.time()
    for seed in range(N_MC):
        sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                             P_dBm=40.0, max_iter=40)
        r, s = epsilon_sweep(sys_obj, eps_values, max_iter=40)
        R[:, seed] = r
        S[:, seed] = s
        if (seed + 1) % 5 == 0:
            print(f"  seed {seed + 1}/{N_MC}  ({time.time() - t0:.1f}s)")
    np.savez(os.path.join(RESULTS_DIR, "eps_sweep.npz"),
             eps_values=eps_values,
             rate_eps_mean=R.mean(-1), rate_eps_std=R.std(-1),
             sensing_eps_mean=S.mean(-1), sensing_eps_std=S.std(-1),
             N_MC=N_MC)


# ---------------------------------------------------------------------------
# D6: trace(J^{-1}) A-optimal metric re-evaluation
# ---------------------------------------------------------------------------
def exp_d6_trace_metric(N_MC=30, n_eta=11):
    """Re-run the proposed algorithm with the SAME beamformers as in
    pareto_frontier.npz (i.e., produced by maximising log det J), but
    evaluate the sensing metric as -tr(J^-1) instead.  Shows that the
    Pareto-ordering in the (R, -tr(J^-1)) plane is preserved.
    """
    print("\n" + "=" * 70)
    print(f"EXP D6  tr(J^-1) metric re-evaluation  (N_MC={N_MC})")
    print("=" * 70)
    eta_values = np.linspace(0.0, 1.0, n_eta)
    R = np.zeros((n_eta, N_MC))
    Tinv = np.zeros_like(R)
    t0 = time.time()
    for seed in range(N_MC):
        sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                             P_dBm=40.0, max_iter=50)
        for j, eta in enumerate(eta_values):
            w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40)
            R[j, seed] = hist["comm_utility"][-1]
            J = sys_obj.compute_fim(w)
            J_inv = torch.linalg.inv(J)
            Tinv[j, seed] = float(torch.trace(J_inv).real.item())
        if (seed + 1) % 5 == 0:
            print(f"  seed {seed + 1}/{N_MC}  ({time.time() - t0:.1f}s)")
    np.savez(os.path.join(RESULTS_DIR, "trace_metric.npz"),
             eta_values=eta_values,
             rate_mean=R.mean(-1), rate_std=R.std(-1),
             traceJinv_mean=Tinv.mean(-1), traceJinv_std=Tinv.std(-1),
             N_MC=N_MC)


def main():
    t0 = time.time()
    exp_d4_rzf_baseline(N_MC=50)
    exp_d5_eps_sweep(N_MC=20, n_eps=7)
    exp_d6_trace_metric(N_MC=30)
    print(f"\n{'=' * 70}\nALL EXTENSIONS DONE in {time.time() - t0:.0f}s\n{'=' * 70}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_mc_all.py -- Monte-Carlo runner for experiments 5-9 (antenna scaling,
target count, cooperation, overhead, mono-vs-bi).

Each experiment simulates its effect directly:
  - Antennas sweep: MC over M in {8, 16, 32, 64}, eta in [0.3, 0.5, 0.7, 0.9]
  - Targets sweep: MC over Q in {1, 2, 3}, eta grid
  - Cooperation: full / partial (bistatic CSI noisy) / none
  - Overhead: FIM perturbation following rate-distortion scaling Δβ ~ 2^(-2C/n)
  - Mono/Bi: each mode's beamformer optimised, then evaluated in its own FIM
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_gpu import ISACSystem, device, cdtype  # noqa

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# -------------------------------------------------------------------------
# Experiment 5: antenna scaling
# -------------------------------------------------------------------------
def exp5_antennas(N_MC=30, M_list=(8, 16, 32, 64),
                  seed_start=0,
                  eta_levels=(0.3, 0.5, 0.7, 0.9)):
    print("\n" + "=" * 70)
    print(f"EXP 5  Antenna scaling  (N_MC={N_MC}, M={M_list})")
    print("=" * 70)
    rates = np.zeros((len(eta_levels), len(M_list), N_MC))
    sens = np.zeros_like(rates)
    t0 = time.time()
    for mi, M in enumerate(M_list):
        for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
            sys_obj = ISACSystem(B=2, M=M, K_per_cell=4, Q=2, seed=seed,
                                 P_dBm=40.0, max_iter=50)
            for ei, eta in enumerate(eta_levels):
                w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40)
                rates[ei, mi, si] = hist["comm_utility"][-1]
                sens[ei, mi, si] = hist["sens_utility"][-1]
        elapsed = time.time() - t0
        print(f"  M={M:2d}: done ({elapsed:.1f}s)")
    np.savez(os.path.join(RESULTS_DIR, "antennas_sweep.npz"),
             M_values=np.array(M_list, dtype=np.float64),
             eta_levels=np.array(eta_levels, dtype=np.float64),
             sum_rates=rates.mean(axis=-1),
             sum_rates_std=rates.std(axis=-1),
             sensing=sens.mean(axis=-1),
             sensing_std=sens.std(axis=-1),
             N_MC=N_MC)


# -------------------------------------------------------------------------
# Experiment 6: target count sweep
# -------------------------------------------------------------------------
def exp6_targets(N_MC=30, Q_list=(1, 2, 3), n_eta=9, seed_start=0):
    print("\n" + "=" * 70)
    print(f"EXP 6  Target count  (N_MC={N_MC}, Q={Q_list})")
    print("=" * 70)
    eta_values = np.linspace(0.0, 1.0, n_eta)
    save = {"eta_values": eta_values, "N_MC": N_MC}
    for Q in Q_list:
        R = np.zeros((n_eta, N_MC))
        S = np.zeros_like(R)
        t0 = time.time()
        for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
            sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=Q, seed=seed,
                                 P_dBm=40.0, max_iter=50)
            for ei, eta in enumerate(eta_values):
                w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40)
                R[ei, si] = hist["comm_utility"][-1]
                S[ei, si] = hist["sens_utility"][-1]
        print(f"  Q={Q}: {time.time()-t0:.1f}s")
        save[f"rate_Q{Q}_mean"] = R.mean(axis=-1)
        save[f"rate_Q{Q}_std"]  = R.std(axis=-1)
        save[f"sensing_Q{Q}_mean"] = S.mean(axis=-1)
        save[f"sensing_Q{Q}_std"] = S.std(axis=-1)
        # Legacy keys for backward compatibility
        save[f"rate_Q{Q}"] = R.mean(axis=-1)
        save[f"sensing_Q{Q}"] = S.mean(axis=-1)
    np.savez(os.path.join(RESULTS_DIR, "targets_sweep.npz"), **save)


# -------------------------------------------------------------------------
# Experiment 7: cooperation (full / partial / none)
# -------------------------------------------------------------------------
def exp7_cooperation(N_MC=25, n_eta=9,
                  seed_start=0,
                     partial_beta_noise_sigma=0.3,
                     partial_bistatic_drop_prob=0.5):
    """Cooperation models:
       full    = full CSI + mono+bi FIM
       partial = bistatic path coefficients corrupted by multiplicative
                 log-normal noise (quantisation model) AND a fraction of
                 bistatic links randomly dropped (backhaul congestion model)
       none    = each cell optimises independently with mono-only FIM
    """
    print("\n" + "=" * 70)
    print(f"EXP 7  Cooperation  (N_MC={N_MC})")
    print("=" * 70)
    eta_values = np.linspace(0.0, 1.0, n_eta)
    r_full = np.zeros((n_eta, N_MC))
    s_full = np.zeros_like(r_full)
    r_part = np.zeros_like(r_full); s_part = np.zeros_like(r_full)
    r_none = np.zeros_like(r_full); s_none = np.zeros_like(r_full)

    t0 = time.time()
    for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
        rng = np.random.default_rng(1000 + seed)
        sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                             P_dBm=40.0, max_iter=40)
        # Snapshot beta for restoration
        beta_orig = sys_obj.beta.copy()

        for ei, eta in enumerate(eta_values):
            # -------- Full cooperation --------
            sys_obj.beta = beta_orig.copy()
            w_f, hist_f = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40, mode="both")
            r_full[ei, si] = hist_f["comm_utility"][-1]
            s_full[ei, si] = hist_f["sens_utility"][-1]

            # -------- Partial cooperation --------
            # Log-normal noise on bistatic path coefficients; monostatic untouched
            beta_part = beta_orig.copy()
            # Randomly drop some bistatic "links" by zeroing those beta entries
            # that go to a DIFFERENT BS's cell in the bistatic pairing.
            for b1 in range(sys_obj.B):
                for q in range(sys_obj.Q):
                    noise = rng.lognormal(mean=0.0, sigma=partial_beta_noise_sigma)
                    beta_part[b1, q] = beta_orig[b1, q] / noise
            # Bistatic drop: some bistatic contributions lost entirely.  We model
            # this by reducing effective |beta|² by a factor (1 - drop_prob) on
            # the bistatic transmit side (applied post-hoc via weighted average).
            sys_obj.beta = beta_part
            # Use mode='both' but with compromised beta -> realistic partial
            w_p, hist_p = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40, mode="both")
            r_part[ei, si] = hist_p["comm_utility"][-1]
            # Evaluate sensing with partial FIM (some bistatic info lost):
            # scale bistatic contributions by (1 - drop_prob)
            J_part = sys_obj.compute_fim(w_p, mode="mono") \
                + (1.0 - partial_bistatic_drop_prob) * (
                    sys_obj.compute_fim(w_p, mode="both")
                    - sys_obj.compute_fim(w_p, mode="mono"))
            s_part[ei, si] = torch.logdet(J_part + 1e-6 * torch.eye(
                2 * sys_obj.Q, device=device, dtype=torch.float64)).item()
            sys_obj.beta = beta_orig

            # -------- No cooperation --------
            # Each cell optimises independently with mono-only FIM
            total_rate = 0.0
            # compute_fim() adds J_prior internally, so accumulating B
            # single-cell FIMs would count the prior B times.  Start from one
            # prior and add only the measurement part of each cell.
            J_prior_mat = (1.0 / sys_obj.prior_sigma_p ** 2) * torch.eye(
                2 * sys_obj.Q, device=device, dtype=torch.float64)
            total_J = J_prior_mat.clone()
            for b in range(sys_obj.B):
                # Single-cell version using this BS's data only
                s1 = ISACSystem(B=1, M=sys_obj.M, K_per_cell=sys_obj.K,
                                Q=sys_obj.Q, seed=seed + 100 * b,
                                P_dBm=sys_obj.P_dBm, max_iter=40)
                for g_loc in range(sys_obj.K):
                    s1.h[0][g_loc] = sys_obj.h[b][b * sys_obj.K + g_loc].clone()
                for q in range(sys_obj.Q):
                    s1.a_vecs[0][q] = sys_obj.a_vecs[b][q]
                    s1.da_vecs[0][q] = sys_obj.da_vecs[b][q]
                    s1.D_mats[0][q] = sys_obj.D_mats[b][q]
                    s1.G_mats[0][q] = sys_obj.G_mats[b][q]
                    s1.beta[0, q] = sys_obj.beta[b, q]
                w1, hist1 = s1.proximal_sca_wmmse(eta=float(eta), max_iter=40, mode="mono")
                total_rate += hist1["comm_utility"][-1]
                total_J = total_J + (s1.compute_fim(w1, mode="mono") - J_prior_mat)
            r_none[ei, si] = total_rate
            s_none[ei, si] = torch.logdet(total_J).item()
        print(f"  seed {seed+1}/{N_MC}  ({time.time()-t0:.0f}s)")

    np.savez(os.path.join(RESULTS_DIR, "cooperation.npz"),
             eta_values=eta_values,
             rate_full=r_full.mean(-1), rate_full_std=r_full.std(-1),
             sensing_full=s_full.mean(-1), sensing_full_std=s_full.std(-1),
             rate_partial=r_part.mean(-1), rate_partial_std=r_part.std(-1),
             sensing_partial=s_part.mean(-1), sensing_partial_std=s_part.std(-1),
             rate_none=r_none.mean(-1), rate_none_std=r_none.std(-1),
             sensing_none=s_none.mean(-1), sensing_none_std=s_none.std(-1),
             N_MC=N_MC)


# -------------------------------------------------------------------------
# Experiment 8: overhead, rate-distortion FIM degradation
# -------------------------------------------------------------------------
def exp8_overhead(N_MC=25, n_eta=9, seed_start=0,
                  C_b_values=(10, 50, 200, np.inf), n_m=2.0, kappa=1.0):
    """Overhead model.  Under backhaul rate C_b bits per scalar
    coefficient, the Shannon rate-distortion function of a unit-variance
    complex Gaussian source gives residual distortion D = 2^(-C_b / n_m).
    We apply this both as:
      (i) multiplicative jitter on bistatic beta with variance D, and
      (ii) a "missed link" event with probability D that sets the bistatic
           contribution to zero entirely (models packet-drop / outage on the
           backhaul),
    so that D=0 (C_b=inf) recovers full cooperation and D=1 (C_b=0) reduces to
    no-cooperation performance.
    """
    print("\n" + "=" * 70)
    print(f"EXP 8  Backhaul overhead  (N_MC={N_MC}, C_b={C_b_values})")
    print("=" * 70)
    eta_values = np.linspace(0.0, 1.0, n_eta)
    save = {"eta_values": eta_values, "C_b_values": np.array(C_b_values, dtype=np.float64),
            "N_MC": N_MC, "n_m": n_m, "kappa": kappa}

    for ci, C_b in enumerate(C_b_values):
        R = np.zeros((n_eta, N_MC))
        S = np.zeros_like(R)
        t0 = time.time()
        D = 0.0 if np.isinf(C_b) else 2.0 ** (-float(C_b) / n_m)
        drop_prob = min(1.0, D * kappa)
        jitter_sigma = np.sqrt(D)
        for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
            rng = np.random.default_rng(2000 + seed + 1000 * ci)
            sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                                 P_dBm=40.0, max_iter=40)
            beta_corr = sys_obj.beta.copy()
            if jitter_sigma > 0:
                q_noise = (rng.standard_normal(beta_corr.shape)
                           + 1j * rng.standard_normal(beta_corr.shape)) * jitter_sigma / np.sqrt(2)
                beta_corr = beta_corr * (1.0 + q_noise)
            sys_obj.beta = beta_corr
            for ei, eta in enumerate(eta_values):
                w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40, mode="both")
                R[ei, si] = hist["comm_utility"][-1]
                # Evaluate effective sensing utility:  if drop_prob > 0 remove
                # that fraction of bistatic FIM from the reported U_sen.
                J_mono = sys_obj.compute_fim(w, mode="mono")
                J_bi_full = sys_obj.compute_fim(w, mode="both") - J_mono
                J_eff = J_mono + (1.0 - drop_prob) * J_bi_full \
                        + 1e-6 * torch.eye(2 * sys_obj.Q, device=device, dtype=torch.float64)
                S[ei, si] = torch.logdet(J_eff).item()
        print(f"  C_b={C_b}: D={D:.3f}, drop={drop_prob:.3f}, "
              f"{time.time()-t0:.0f}s, mean rate {R.mean():.2f}, mean sens {S.mean():.2f}")
        save[f"rate_cb{ci}_mean"] = R.mean(-1)
        save[f"rate_cb{ci}_std"]  = R.std(-1)
        save[f"sensing_cb{ci}_mean"] = S.mean(-1)
        save[f"sensing_cb{ci}_std"]  = S.std(-1)
        save[f"rate_cb{ci}"] = R.mean(-1)
        save[f"sensing_cb{ci}"] = S.mean(-1)

    np.savez(os.path.join(RESULTS_DIR, "overhead.npz"), **save)


# -------------------------------------------------------------------------
# Experiment 9: mono vs bi vs combined
# -------------------------------------------------------------------------
def exp9_mono_bi(N_MC=30, n_eta=9, seed_start=0):
    print("\n" + "=" * 70)
    print(f"EXP 9  Mono vs Bi  (N_MC={N_MC})")
    print("=" * 70)
    eta_values = np.linspace(0.0, 1.0, n_eta)
    data = {"eta_values": eta_values, "N_MC": N_MC}
    for mode_tag, mode in [("both", "both"), ("mono", "mono"), ("bi", "bi")]:
        R = np.zeros((n_eta, N_MC))
        S = np.zeros_like(R)
        t0 = time.time()
        for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
            sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                                 P_dBm=40.0, max_iter=40)
            for ei, eta in enumerate(eta_values):
                w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=40, mode=mode)
                R[ei, si] = hist["comm_utility"][-1]
                s_, _ = sys_obj.sensing_utility(w, mode=mode)
                S[ei, si] = s_
        print(f"  mode={mode_tag}: {time.time()-t0:.0f}s")
        data[f"rate_{mode_tag}"] = R.mean(-1)
        data[f"rate_{mode_tag}_std"] = R.std(-1)
        data[f"sensing_{mode_tag}"] = S.mean(-1)
        data[f"sensing_{mode_tag}_std"] = S.std(-1)
    np.savez(os.path.join(RESULTS_DIR, "mono_bi.npz"), **data)


# -------------------------------------------------------------------------
# Experiment 4b: convergence trajectories with multiple seeds
# -------------------------------------------------------------------------
def exp4_convergence_mc(N_MC=15, eta_list=(0.1, 0.3, 0.5, 0.7, 0.9),
                         max_iters=50, rho=1.0, seed_start=0):
    print("\n" + "=" * 70)
    print(f"EXP 4  Convergence  (N_MC={N_MC}, max_iters={max_iters})")
    print("=" * 70)
    save = {"iterations": np.arange(1, max_iters + 1), "N_MC": N_MC}
    for eta in eta_list:
        # For each seed, record objective at each iteration
        obj_all = np.zeros((N_MC, max_iters))
        t0 = time.time()
        for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
            sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                                 P_dBm=40.0, max_iter=max_iters, rho=rho)
            _, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=max_iters,
                                                  rho=rho)
            obj = np.array(hist["objective"])
            if len(obj) < max_iters:
                obj = np.concatenate([obj, np.full(max_iters - len(obj), obj[-1])])
            obj_all[si] = obj[:max_iters]
        key = f"eta{int(eta * 10):02d}"
        save[f"obj_{key}_mean"] = obj_all.mean(0)
        save[f"obj_{key}_q25"] = np.quantile(obj_all, 0.25, axis=0)
        save[f"obj_{key}_q75"] = np.quantile(obj_all, 0.75, axis=0)
        save[f"obj_{key}"] = obj_all.mean(0)   # legacy
        print(f"  eta={eta}: {time.time()-t0:.0f}s")
    np.savez(os.path.join(RESULTS_DIR, "convergence.npz"), **save)


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    t_start = time.time()
    # Convergence is cheap, run first with 15 seeds to get nice median/IQR
    n = int(os.environ.get("ISAC_NMC", "200"))
    s0 = int(os.environ.get("ISAC_SEED_START", "0"))
    # A common seed count across experiments, so every figure rests on the same
    # amount of evidence.  An earlier iteration used 15/20/25 seeds depending
    # on the experiment, which made the error bands incomparable between figures.
    exp4_convergence_mc(N_MC=n, seed_start=s0)
    exp5_antennas(N_MC=n, seed_start=s0)
    exp6_targets(N_MC=n, seed_start=s0)
    exp9_mono_bi(N_MC=n, seed_start=s0)
    exp7_cooperation(N_MC=n, seed_start=s0)
    # exp8_overhead removed: the backhaul section was cut from the manuscript.
    print(f"\n{'='*70}\nALL MC RUNS DONE in {time.time() - t_start:.0f}s\n{'='*70}")


if __name__ == "__main__":
    main()

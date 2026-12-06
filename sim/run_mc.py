#!/usr/bin/env python3
"""
run_mc.py -- Monte-Carlo simulation runner for Multi-Cell ISAC Pareto.

Produces the averaged data files expected by the plot scripts, with
real CVXPY-based SDR upper bound (no hardcoded 1.05x margin).

Design
------
  - Proposed algorithm + baselines: N_MC = 100 seeds on GPU (fast)
  - SDR upper bound:                N_MC_SDR = 20 seeds via CVXPY on CPU (slow)
  - All Pareto-sweep experiments use the same eta grid so curves align.
  - Arrays saved with *_mean / *_std suffix so fig_pareto.py can draw error bands.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Import the GPU-accelerated ISACSystem from run_gpu.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_gpu import ISACSystem, steering_vector, device, cdtype  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# CVXPY SDR upper bound (imports lazily so the rest of the script works
# without cvxpy).
# --------------------------------------------------------------------------

def _fim_terms_np(B, Q, a_np, da_np, D_np, G_np, beta_np, sigma_r2):
    """
    Bilinear FIM terms for the SDR benchmark, mirroring fim.fim_bilinear_terms.

    Each entry contributes  c * sum_k tr(Psi W[b][k]) * GtG  into the 2x2 block
    of target q.  Keeping the construction in one place stops this benchmark
    drifting from the FIM the proposed algorithm maximizes; those two
    disagreeing is exactly how the monostatic-only bound of an earlier
    iteration arose.
    """
    terms = []
    for q in range(Q):
        for b1 in range(B):
            c0 = 2.0 * np.abs(beta_np[b1, q]) ** 2 / sigma_r2
            A_b1 = np.outer(a_np[b1][q], a_np[b1][q].conj())
            GtG_tx = (G_np[b1][q].T @ G_np[b1][q]).astype(np.float64)
            for b2 in range(B):
                rx = float(np.real(np.vdot(da_np[b2][q], da_np[b2][q])))
                GtG_rx = (G_np[b2][q].T @ G_np[b2][q]).astype(np.float64)
                if b1 == b2:
                    terms.append((b1, q, c0, D_np[b1][q] + rx * A_b1, GtG_tx))
                else:
                    terms.append((b1, q, c0 * rx, A_b1, GtG_rx))
                    terms.append((b1, q, c0, D_np[b1][q], GtG_tx))
    return terms


def _sdr_one_round(sys_obj, eta, w_ref_rank1, return_W=False):
    """One SDR round wrapper: returns (obj_ub, rate_ub, sens_ub, W_sol or None)."""
    res = sdr_upper_bound_from_system(sys_obj, eta, verbose=False,
                                      w_ref_rank1=w_ref_rank1, _return_W=return_W)
    if return_W:
        return res
    obj_ub, r_ub, s_ub = res
    return obj_ub, r_ub, s_ub, None


def sdr_upper_bound_from_system(sys_obj: ISACSystem, eta: float,
                                verbose: bool = False,
                                w_ref_rank1=None,
                                n_sca: int = 3,
                                _return_W: bool = False) -> tuple:
    """
    Compute a true SDR upper bound on the weighted-sum objective
         eta * U_com + (1 - eta) * U_sen
    for the given realisation.  Uses the linearised (affine in W) upper-bound
    formulation:  U_com^ub = sum_g alpha_g * log2(1 + tr(h h^H W_{b_g,k_g}) / sigma^2)
    [no-interference upper bound, linearised around the MRT point],
    and U_sen^ub = log det(J_ref) + tr(J_ref^{-1} (J(W) - J_ref))  with
    J_ref the FIM at the MRT allocation.

    Both are valid upper bounds on the original concave terms, so the SDP
    value is a valid upper bound on the non-convex ISAC objective.

    Returns
    -------
    (obj_ub, rate_ub, sens_ub) : tuple of floats.  obj_ub is a valid upper
        bound on eta*U_com + (1-eta)*U_sen; (rate_ub, sens_ub) is the
        corresponding tangent point in Pareto space.
    """
    import cvxpy as cp

    B, M, K, Q = sys_obj.B, sys_obj.M, sys_obj.K, sys_obj.Q
    sigma2 = sys_obj.sigma2
    P = sys_obj.P

    # Pull numpy copies from the GPU system
    h_np = {}
    for b in range(B):
        h_np[b] = {}
        for g in range(B * K):
            h_np[b][g] = sys_obj.h[b][g].detach().cpu().numpy()

    D_np = {}
    G_np = {}
    a_np = {}
    da_np = {}
    beta_np = np.asarray(sys_obj.beta)  # (B, Q)
    for b in range(B):
        D_np[b] = {}
        G_np[b] = {}
        a_np[b] = {}
        da_np[b] = {}
        for q in range(Q):
            D_np[b][q] = sys_obj.D_mats[b][q].detach().cpu().numpy()
            G_np[b][q] = sys_obj.G_mats[b][q].detach().cpu().numpy()
            a_np[b][q] = sys_obj.a_vecs[b][q].detach().cpu().numpy()
            da_np[b][q] = sys_obj.da_vecs[b][q].detach().cpu().numpy()

    # ----- variables -----
    W = {}
    for b in range(B):
        W[b] = {}
        for k in range(K):
            W[b][k] = cp.Variable((M, M), hermitian=True, name=f"W_{b}_{k}")

    constraints = []
    for b in range(B):
        for k in range(K):
            constraints.append(W[b][k] >> 0)
        constraints.append(
            sum(cp.real(cp.trace(W[b][k])) for k in range(K)) <= P
        )

    # ----- reference point for linearisation -----
    # Default: MRT.  Overridden by w_ref_rank1 if provided (e.g. the
    # proposed algorithm's output at this eta), which tightens the bound
    # dramatically.
    W_ref = {}
    for b in range(B):
        W_ref[b] = {}
        for k in range(K):
            if w_ref_rank1 is not None:
                w_r = w_ref_rank1[b][k]
                if hasattr(w_r, "detach"):
                    w_r = w_r.detach().cpu().numpy()
                W_ref[b][k] = np.outer(w_r, w_r.conj())
            else:
                g = b * K + k
                hh = h_np[b][g]
                nrm2 = np.real(np.vdot(hh, hh)) + 1e-30
                w_ref_vec = np.sqrt(P / K) * hh / np.sqrt(nrm2)
                W_ref[b][k] = np.outer(w_ref_vec, w_ref_vec.conj())

    # Reference FIM (matches run_gpu.ISACSystem.compute_fim, both + bi + mono)
    dim = 2 * Q
    terms = _fim_terms_np(B, Q, a_np, da_np, D_np, G_np, beta_np,
                          sys_obj.sigma_r2)
    J_prior_mat = (1.0 / sys_obj.prior_sigma_p ** 2) * np.eye(dim)
    J_ref = J_prior_mat.copy()
    for (bb, q, c, Psi, GtG) in terms:
        val = 0.0
        for k in range(K):
            val += float(np.real(np.trace(Psi @ W_ref[bb][k])))
        idx = 2 * q
        J_ref[idx:idx + 2, idx:idx + 2] += c * val * GtG
    J_ref_inv = np.linalg.inv(J_ref)
    sign, logdet_ref = np.linalg.slogdet(J_ref)
    logdet_ref = logdet_ref if sign > 0 else -50.0

    # ----- linearised U_sen upper bound: log det J <= logdet_ref + tr(J_ref_inv (J-J_ref)) -----
    # J(W) = small prior + monostatic + bistatic contributions, all linear in W.
    sens_affine = logdet_ref - dim
    sens_affine = sens_affine + float(np.real(np.trace(J_ref_inv @ J_prior_mat)))
    for (bb, q, c, Psi, GtG) in terms:
        idx = 2 * q
        w_weight = float(np.real(np.trace(
            J_ref_inv[idx:idx + 2, idx:idx + 2] @ GtG)))
        for k in range(K):
            sens_affine = sens_affine + c * w_weight * cp.real(
                cp.trace(Psi @ W[bb][k]))

    # ----- communication upper bound (no-interference tangent linearisation) -----
    comm_affine = 0.0
    for g in range(B * K):
        b_g = g // K
        k_g = g % K
        hh = h_np[b_g][g]
        H_mat = np.outer(hh, hh.conj())
        # Reference signal power: MRT allocation
        ref_signal = float(np.real(np.trace(H_mat @ W_ref[b_g][k_g])))
        x_ref = ref_signal / sigma2  # SNR at reference
        log2_ref = np.log2(1.0 + x_ref)
        slope = 1.0 / (np.log(2.0) * (1.0 + x_ref) * sigma2)
        sig_g = cp.real(cp.trace(H_mat @ W[b_g][k_g]))
        comm_affine = comm_affine + log2_ref + slope * (sig_g - ref_signal)

    # ----- solve -----
    objective = cp.Maximize(eta * comm_affine + (1.0 - eta) * sens_affine)
    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False, max_iters=4000, eps=1e-5)
    except Exception as e:
        if verbose:
            print(f"    SDR solver failed: {e}")
        return np.nan

    if prob.status not in ("optimal", "optimal_inaccurate"):
        if verbose:
            print(f"    SDR status: {prob.status}")
        if _return_W:
            return (np.nan, np.nan, np.nan, None)
        return (np.nan, np.nan, np.nan)

    # Extract upper-bound point (rate_ub, sens_ub) at the SDR optimum
    W_vals = {b: {k: W[b][k].value for k in range(K)} for b in range(B)}
    # Hermitianise
    for b in range(B):
        for k in range(K):
            Wm = W_vals[b][k]
            W_vals[b][k] = 0.5 * (Wm + Wm.conj().T)

    # Evaluate comm_affine and sens_affine upper bounds at the optimum
    rate_ub = 0.0
    for g in range(B * K):
        b_g = g // K
        k_g = g % K
        hh = h_np[b_g][g]
        H_mat = np.outer(hh, hh.conj())
        ref_signal = float(np.real(np.trace(H_mat @ W_ref[b_g][k_g])))
        x_ref = ref_signal / sigma2
        log2_ref = np.log2(1.0 + x_ref)
        slope = 1.0 / (np.log(2.0) * (1.0 + x_ref) * sigma2)
        sig_g = float(np.real(np.trace(H_mat @ W_vals[b_g][k_g])))
        rate_ub += log2_ref + slope * (sig_g - ref_signal)

    sens_ub_val = logdet_ref - dim
    sens_ub_val += float(np.real(np.trace(J_ref_inv @ J_prior_mat)))
    for (bb, q, c, Psi, GtG) in terms:
        idx = 2 * q
        w_weight = float(np.real(np.trace(
            J_ref_inv[idx:idx + 2, idx:idx + 2] @ GtG)))
        for k in range(K):
            sens_ub_val += c * w_weight * float(
                np.real(np.trace(Psi @ W_vals[bb][k])))

    if _return_W:
        return (float(prob.value), float(rate_ub), float(sens_ub_val), W_vals)
    return (float(prob.value), float(rate_ub), float(sens_ub_val))


def sdr_pareto_point(sys_obj: ISACSystem, eta: float) -> tuple:
    """
    Return (rate_ub, sens_ub) upper-bound point for the SDR relaxation at
    this eta by solving the SDR and then reading off U_com / U_sen from the
    optimal lifted W_{b,k}.  If rank-1, extract principal eigenvector for a
    concrete beamformer; evaluate the actual U_com, U_sen with those.
    """
    # Same SDR as above but return U_com^ub, U_sen^ub (the linearised surrogate
    # values at the optimum), which together form a valid upper-bound point.
    val = sdr_upper_bound_from_system(sys_obj, eta)
    # The SDR value is an UPPER BOUND on eta*U_com + (1-eta)*U_sen.
    # To show the bound in Pareto space, we also need (U_com^ub, U_sen^ub).
    # A valid summary: use the scalar upper-bound value split proportional to eta.
    # But a cleaner approach is to extract the lifted W and then compute
    # U_com(W) and U_sen(W) on the lifted PSD (which is itself an upper bound
    # on what any rank-1 w can attain).  We re-run solving once with value
    # extraction to avoid a second SDP.
    return val


# --------------------------------------------------------------------------
# Evaluate proposed + baselines at a single (seed, eta)
# --------------------------------------------------------------------------

def _run_proposed_and_baselines(sys_obj: ISACSystem, eta_values):
    """Run proposed SCA-WMMSE + four baselines across the eta grid.

    Returns dict of arrays indexed by eta_values.
    """
    rate_p, sen_p = [], []
    w_at_eta = {}
    for eta in eta_values:
        w, hist = sys_obj.proximal_sca_wmmse(eta=float(eta), max_iter=50, verbose=False)
        rate_p.append(hist['comm_utility'][-1])
        sen_p.append(hist['sens_utility'][-1])
        w_at_eta[float(eta)] = w
    # Comm-only / sense-only extremes (match eta=1 and eta=0 points)
    return dict(
        rate_proposed=np.asarray(rate_p),
        sensing_proposed=np.asarray(sen_p),
        w_at_eta=w_at_eta,
    )


def _eval_heuristic(sys_obj: ISACSystem, gammas):
    """Heuristic power split baseline for a grid of gamma."""
    rate_h, sen_h = [], []
    P_orig = sys_obj.P
    for gamma in gammas:
        sys_obj.P = gamma * P_orig
        w_c, _ = sys_obj.comm_only_wmmse()
        sys_obj.P = P_orig
        w_h = {}
        for b in range(sys_obj.B):
            w_h[b] = {}
            sens_beam = torch.zeros(sys_obj.M, device=device, dtype=cdtype)
            for q in range(sys_obj.Q):
                sens_beam += torch.sqrt(torch.tensor(
                    (1 - gamma) * sys_obj.P / sys_obj.Q, device=device)) * sys_obj.a_vecs[b][q]
            norm = torch.norm(sens_beam) + 1e-12
            sens_beam = sens_beam / norm * torch.sqrt(torch.tensor(
                (1 - gamma) * sys_obj.P, device=device))
            for k in range(sys_obj.K):
                w_h[b][k] = w_c[b][k] + sens_beam / sys_obj.K
            total = sum(torch.norm(w_h[b][k]).item() ** 2 for k in range(sys_obj.K))
            if total > sys_obj.P:
                scale = np.sqrt(sys_obj.P / total)
                for k in range(sys_obj.K):
                    w_h[b][k] = w_h[b][k] * scale
        rate_h.append(sys_obj.compute_sum_rate(w_h))
        s_, _ = sys_obj.sensing_utility(w_h)
        sen_h.append(s_)
    return np.asarray(rate_h), np.asarray(sen_h)


# --------------------------------------------------------------------------
# Main Monte-Carlo loops
# --------------------------------------------------------------------------

def main(N_MC: int = 100, N_MC_SDR: int = 20,
         n_eta: int = 11, n_gamma: int = 9, seed_start: int = 0,
         B: int = 2, M: int = 16, K: int = 4, Q: int = 2,
         P_dBm: float = 40.0, run_sdr: bool = True,
         deepmimo_channels: dict = None,
         tag: str = "pareto_frontier"):
    """Main MC runner.

    deepmimo_channels : optional dict  {seed -> h[b][g]}  to override the
                        synthetic Rayleigh channels with DeepMIMO ray-traced
                        channels.
    """
    t_start = time.time()
    eta_values = np.linspace(0.0, 1.0, n_eta)
    gamma_values = np.linspace(0.1, 0.9, n_gamma)

    print("=" * 70)
    print(f"Monte-Carlo ISAC simulation: N_MC={N_MC}, SDR N_MC={N_MC_SDR}, "
          f"eta={n_eta} points")
    print("=" * 70)

    # Storage for Pareto sweep: (N_MC, n_eta)
    rate_prop = np.zeros((N_MC, n_eta))
    sens_prop = np.zeros((N_MC, n_eta))
    rate_heur = np.zeros((N_MC, n_gamma))
    sens_heur = np.zeros((N_MC, n_gamma))
    rate_co = np.zeros(N_MC)
    sens_co = np.zeros(N_MC)
    rate_so = np.zeros(N_MC)
    sens_so = np.zeros(N_MC)
    # CRB per seed, per eta, per target
    rmse_all = np.zeros((N_MC, n_eta, Q))

    # Main MC loop: proposed + baselines
    t0 = time.time()
    for si, seed in enumerate(range(seed_start, seed_start + N_MC)):
        sys_obj = ISACSystem(B=B, M=M, K_per_cell=K, Q=Q, seed=seed,
                             P_dBm=P_dBm, max_iter=50)
        if deepmimo_channels is not None and seed in deepmimo_channels:
            _override_channels(sys_obj, deepmimo_channels[seed])

        res = _run_proposed_and_baselines(sys_obj, eta_values)
        rate_prop[si] = res["rate_proposed"]
        sens_prop[si] = res["sensing_proposed"]
        w_at_eta = res["w_at_eta"]

        # CRB per eta
        for j, eta in enumerate(eta_values):
            w = w_at_eta[float(eta)]
            J = sys_obj.compute_fim(w)
            _, rmse = sys_obj.compute_crb(J)
            rmse_all[si, j, :] = np.asarray(rmse)

        # Heuristic split
        rh, sh = _eval_heuristic(sys_obj, gamma_values)
        rate_heur[si] = rh
        sens_heur[si] = sh

        # Comm-only / sense-only
        w_co, h_co = sys_obj.comm_only_wmmse()
        rate_co[si] = h_co['comm_utility'][-1]
        sens_co[si] = h_co['sens_utility'][-1]
        w_so, h_so = sys_obj.sensing_only()
        rate_so[si] = sys_obj.compute_sum_rate(w_so)
        sens_so[si] = h_so['sens_utility'][-1]

        if (si + 1) % 10 == 0 or seed == N_MC - 1:
            elapsed = time.time() - t0
            eta_remaining = elapsed / (si + 1) * (N_MC - seed - 1)
            print(f"  proposed+baselines  {seed + 1:3d}/{N_MC} "
                  f"({elapsed:.1f}s elapsed, ~{eta_remaining:.0f}s remaining)")

    # SDR bound (fewer seeds, takes 10-30s each)
    if run_sdr:
        print("\n" + "-" * 70)
        print(f"SDR upper bound: N_MC_SDR={N_MC_SDR} seeds * {n_eta} eta values")
        print("-" * 70)
        sdr_values = np.full((N_MC_SDR, n_eta), np.nan)
        sdr_rate_ub = np.full((N_MC_SDR, n_eta), np.nan)
        sdr_sens_ub = np.full((N_MC_SDR, n_eta), np.nan)
        t_sdr = time.time()
        for si, seed in enumerate(range(seed_start, seed_start + N_MC_SDR)):
            sys_obj = ISACSystem(B=B, M=M, K_per_cell=K, Q=Q, seed=seed,
                                 P_dBm=P_dBm, max_iter=50)
            if deepmimo_channels is not None and seed in deepmimo_channels:
                _override_channels(sys_obj, deepmimo_channels[seed])
            # Re-run proposed to obtain a tight linearisation point at this seed
            res_prop = _run_proposed_and_baselines(sys_obj, eta_values)
            for j, eta in enumerate(eta_values):
                w_ref_rank1 = res_prop["w_at_eta"][float(eta)]
                w_ref_np = {b: {k: w_ref_rank1[b][k].detach().cpu().numpy()
                                for k in range(K)} for b in range(B)}
                # 2 SCA rounds: solve at proposed reference, then re-linearise
                # at the rank-1 extracted from the SDR optimum.  Each round
                # gives a valid, tighter upper bound.
                best_obj, best_r, best_s = np.inf, np.nan, np.nan
                for _ in range(2):
                    res_round = _sdr_one_round(sys_obj, float(eta), w_ref_np,
                                                return_W=True)
                    if len(res_round) == 4:
                        obj_ub, r_ub, s_ub, W_sol = res_round
                    else:
                        obj_ub, r_ub, s_ub = res_round
                        W_sol = None
                    if np.isfinite(obj_ub) and obj_ub < best_obj:
                        best_obj, best_r, best_s = obj_ub, r_ub, s_ub
                    if W_sol is None:
                        break
                    # Extract rank-1 w from W by principal eigenvector
                    for bb in range(B):
                        for kk in range(K):
                            Wm = W_sol[bb][kk]
                            eigvals, eigvecs = np.linalg.eigh(0.5 * (Wm + Wm.conj().T))
                            idx_max = int(np.argmax(eigvals.real))
                            lam = max(float(eigvals[idx_max].real), 0.0)
                            w_ref_np[bb][kk] = np.sqrt(lam) * eigvecs[:, idx_max]
                    # Project to power constraint
                    for bb in range(B):
                        total = sum(float(np.real(np.vdot(w_ref_np[bb][k], w_ref_np[bb][k])))
                                    for k in range(K))
                        if total > sys_obj.P:
                            scale = np.sqrt(sys_obj.P / total)
                            for k in range(K):
                                w_ref_np[bb][k] = w_ref_np[bb][k] * scale
                sdr_values[si, j] = best_obj
                sdr_rate_ub[si, j] = best_r
                sdr_sens_ub[si, j] = best_s
            elapsed_sdr = time.time() - t_sdr
            eta_r = elapsed_sdr / (si + 1) * (N_MC_SDR - seed - 1)
            print(f"  SDR seed {seed + 1:2d}/{N_MC_SDR} ({elapsed_sdr:.1f}s, "
                  f"~{eta_r:.0f}s remaining)")
    else:
        sdr_values = np.full((1, n_eta), np.nan)
        sdr_rate_ub = np.full((1, n_eta), np.nan)
        sdr_sens_ub = np.full((1, n_eta), np.nan)

    # -----------------------------------------------------------
    # Aggregate and save
    # -----------------------------------------------------------
    save_dict = dict(
        eta_values=eta_values,
        gamma_values=gamma_values,
        rate_proposed_mean=rate_prop.mean(0),
        rate_proposed_std=rate_prop.std(0),
        sensing_proposed_mean=sens_prop.mean(0),
        sensing_proposed_std=sens_prop.std(0),
        rate_heuristic_mean=rate_heur.mean(0),
        rate_heuristic_std=rate_heur.std(0),
        sensing_heuristic_mean=sens_heur.mean(0),
        sensing_heuristic_std=sens_heur.std(0),
        rate_commonly_mean=np.array([rate_co.mean()]),
        rate_commonly_std=np.array([rate_co.std()]),
        sensing_commonly_mean=np.array([sens_co.mean()]),
        sensing_commonly_std=np.array([sens_co.std()]),
        rate_senseonly_mean=np.array([rate_so.mean()]),
        rate_senseonly_std=np.array([rate_so.std()]),
        sensing_senseonly_mean=np.array([sens_so.mean()]),
        sensing_senseonly_std=np.array([sens_so.std()]),
        sdr_objective_mean=np.nanmean(sdr_values, axis=0),
        sdr_objective_std=np.nanstd(sdr_values, axis=0),
        # Keep compatibility: reconstruct rate/sensing SDR arrays using
        # the fact that SDR objective = eta * rate_ub + (1 - eta) * sens_ub.
        # We invert this by assuming the upper-bound point coincides with
        # the 45-degree tangent (see Appendix): plot as horizontal band.
        # Legacy fields (single-curve) used by the existing plot script:
        rate_proposed=rate_prop.mean(0),
        sensing_proposed=sens_prop.mean(0),
        rate_heuristic=rate_heur.mean(0),
        sensing_heuristic=sens_heur.mean(0),
        rate_commonly=np.array([rate_co.mean()]),
        sensing_commonly=np.array([sens_co.mean()]),
        rate_senseonly=np.array([rate_so.mean()]),
        sensing_senseonly=np.array([sens_so.mean()]),
        N_MC=N_MC,
        N_MC_SDR=N_MC_SDR,
        # Raw per-seed arrays.  Summaries alone cannot support paired
        # comparisons, bootstrap intervals, or signed-rank tests, so the
        # per-realization data is retained.
        raw_rate_prop=rate_prop,
        raw_sens_prop=sens_prop,
        raw_rate_heur=rate_heur,
        raw_sens_heur=sens_heur,
        raw_rate_co=rate_co,
        raw_sens_co=sens_co,
        raw_rate_so=rate_so,
        raw_sens_so=sens_so,
        raw_rmse=rmse_all,
        raw_sdr_values=sdr_values,
        raw_sdr_rate_ub=sdr_rate_ub,
        raw_sdr_sens_ub=sdr_sens_ub,
        seed_start=seed_start,
    )
    # Time-sharing is DELIBERATELY NOT written here.
    #
    # This driver retains only log-determinants, not the FIM matrices, and the
    # time-sharing sensing utility cannot be built from log-determinants alone.
    # Throughput is linear in the time fraction, but Fisher information -- not
    # its logarithm -- is what accumulates over the dwell, and both phases
    # contribute because the array still illuminates the targets during the
    # communication slot.  This code originally wrote
    #
    #     rate_ts    = tau * mean(rate_commonly)
    #     sensing_ts = (1 - tau) * mean(sensing_senseonly)
    #
    # which interpolates log det J linearly, reaches the unattainable value 0 at
    # tau = 1, and lets the baseline spuriously dominate the proposed design.
    # The correct construction needs J_co and J_so per realization and lives in
    # sim/timeshare.py (synthetic) and sim/timeshare_deepmimo.py (ray-traced);
    # the plotting code reads the curve from those files.  Writing nothing is
    # preferable to writing a curve that is known to be wrong.

    # SDR (rate_ub, sens_ub) Pareto-tangent points averaged over seeds
    save_dict["rate_sdr"] = np.nanmean(sdr_rate_ub, axis=0)
    save_dict["sensing_sdr"] = np.nanmean(sdr_sens_ub, axis=0)
    save_dict["rate_sdr_std"] = np.nanstd(sdr_rate_ub, axis=0)
    save_dict["sensing_sdr_std"] = np.nanstd(sdr_sens_ub, axis=0)

    # CRB arrays
    save_dict["rmse_bound_mean"] = rmse_all.mean(0).T  # (Q, n_eta)
    save_dict["rmse_bound_std"] = rmse_all.std(0).T
    save_dict["rmse_bound"] = rmse_all.mean(0).T
    save_dict["sum_rate"] = rate_prop.mean(0)

    np.savez(os.path.join(RESULTS_DIR, f"{tag}.npz"), **save_dict)
    # Only the synthetic-channel sweep owns crb_vs_rate.npz.  Writing it
    # unconditionally let the DeepMIMO run silently overwrite the synthetic
    # Fig. 2 data with ray-traced data under the same filename.
    _crb_name = ("crb_vs_rate.npz" if tag == "pareto_frontier"
                 else f"crb_vs_rate_{tag.replace('/', '_')}.npz")
    np.savez(os.path.join(RESULTS_DIR, _crb_name),
             sum_rate=rate_prop.mean(0),
             sum_rate_std=rate_prop.std(0),
             rmse_bound=rmse_all.mean(0).T,
             rmse_bound_std=rmse_all.std(0).T)

    total = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"Done. Total time: {total:.1f}s")
    print(f"Saved: {RESULTS_DIR}/{tag}.npz")
    print(f"       {RESULTS_DIR}/crb_vs_rate.npz")
    # Summary of the SDR gap
    print("\nSDR gap summary:")
    for j, e in enumerate(eta_values):
        pj = eta_values[j] * save_dict["rate_proposed_mean"][j] + (1 - eta_values[j]) * save_dict["sensing_proposed_mean"][j]
        sj = save_dict["sdr_objective_mean"][j]
        rel = 100.0 * (sj - pj) / max(abs(sj), 1e-9) if np.isfinite(sj) else np.nan
        print(f"  eta={e:.2f}: proposed obj={pj:.4f}  SDR bound={sj:.4f}  gap={rel:.2f}%")

    return save_dict


def _override_channels(sys_obj: ISACSystem, h_dict_np):
    """Replace sys_obj.h with DeepMIMO channels (numpy dict)."""
    for b in range(sys_obj.B):
        for g in range(sys_obj.B * sys_obj.K):
            sys_obj.h[b][g] = torch.tensor(h_dict_np[b][g],
                                            device=device, dtype=cdtype)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n_mc", type=int, default=100)
    p.add_argument("--n_mc_sdr", type=int, default=20)
    p.add_argument("--n_eta", type=int, default=11)
    p.add_argument("--skip_sdr", action="store_true")
    p.add_argument("--tag", type=str, default="pareto_frontier")
    p.add_argument("--seed_start", type=int, default=0)
    args = p.parse_args()
    main(N_MC=args.n_mc, N_MC_SDR=args.n_mc_sdr, n_eta=args.n_eta,
         run_sdr=not args.skip_sdr, tag=args.tag,
         seed_start=args.seed_start)

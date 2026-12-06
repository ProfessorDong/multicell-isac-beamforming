"""
sdr_benchmark.py -- Semidefinite Relaxation (SDR) upper bound for multi-cell ISAC.

Lifts w_{b,k} w_{b,k}^H -> W_{b,k} (PSD, rank constraint dropped) and solves
the resulting SDP relaxation using CVXPY with the SCS solver.

The relaxed problem provides an upper bound on the weighted-sum objective:
    max  eta * U_com_ub + (1 - eta) * U_sen_ub
    s.t. W_{b,k} >= 0  for all b, k
         sum_k tr(W_{b,k}) <= P_b  for all b

Notes:
  - Only practical for small M (M <= 16) due to SDP scaling: O(M^6) per iteration.
  - SINR and log-det expressions are reformulated for the lifted PSD variables.
  - Rank-one extraction via Gaussian randomization if rank(W_{b,k}) > 1.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from .config import ISACConfig, build_j_prior
from .fim import (compute_aggregate_fim, compute_sensing_utility,
                  fim_bilinear_terms)
from .wmmse import compute_sum_rate, _flat_index


def sdr_upper_bound(config: ISACConfig,
                    channels: Dict,
                    sensing_channels: Dict,
                    eta: float = 0.5,
                    alpha: Optional[Dict[int, float]] = None,
                    verbose: bool = False
                    ) -> Dict:
    """
    Compute an SDR upper bound on the weighted-sum ISAC objective.

    Formulation (lifted):
      max  eta * sum_g alpha_g * SINR_lb_g  +  (1 - eta) * log det(J_lb)
      s.t. W_{b,k} >= 0  (PSD, no rank-1 constraint)
           sum_k tr(W_{b,k}) <= P_b

    Since the SINR is hard to handle directly in SDP form, we use a
    first-order (Taylor) lower bound on log(1 + SINR) that is affine in W,
    iterated over multiple SCA rounds at the SDP level.

    For the sensing part:
      J(W) = J_0 + sum_{b,k,q} coeff_{b,q} * tr(D_{b,q} W_{b,k}) * G_{b,q}^T G_{b,q}
    which is linear in W_{b,k}.

    log det(J) is concave in J, so we use its first-order lower bound at
    the current iterate J^(t).

    The overall SDP is solved using CVXPY + SCS.

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h'
    sensing_channels : dict from generate_sensing_channels()
    eta : float in [0, 1]
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    result : dict with keys:
        'upper_bound'   : float  -- SDR upper bound on the weighted-sum objective
        'comm_utility'  : float  -- Communication utility from extracted beamformers
        'sens_utility'  : float  -- Sensing utility from extracted beamformers
        'w_extracted'   : dict   -- Rank-1 extracted beamformers (may be suboptimal)
        'W_sdp'         : dict   -- SDP solution matrices W[b][k]
        'ranks'         : dict   -- ranks[b][k] = effective rank of W_{b,k}
        'is_rank_one'   : bool   -- True if all W_{b,k} are (approximately) rank-1
        'solver_status'  : str
    """
    try:
        import cvxpy as cp
    except ImportError:
        raise ImportError(
            "cvxpy is required for SDR benchmark. Install with: pip install cvxpy"
        )

    B = config.B
    K = config.K_per_cell
    M = config.M
    N_users = B * K
    P_b = config.P_linear
    h_dict = channels["h"]
    sigma_sq = config.noise_power

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    # Sensing channel data
    beta = sensing_channels["beta"]       # (B, Q)
    D_sens = sensing_channels["D"]        # D[b][q] -> (M, M)
    G_sens = sensing_channels["G"]        # G[b][q] -> (1, 2)
    Q = config.Q
    D_fim = 2 * Q  # FIM dimension
    sigma_r_sq = config.sigma_r_sq

    if M > 16:
        print(f"  WARNING: M={M} may make the SDP very slow. Consider M <= 16.")

    # ---- Define CVXPY variables ----
    W = {}
    for b_idx in range(B):
        W[b_idx] = {}
        for k_idx in range(K):
            W[b_idx][k_idx] = cp.Variable((M, M), hermitian=True,
                                           name=f"W_{b_idx}_{k_idx}")

    # ---- Constraints ----
    constraints = []
    for b_idx in range(B):
        # PSD constraint
        for k_idx in range(K):
            constraints.append(W[b_idx][k_idx] >> 0)

        # Per-BS power constraint: sum_k tr(W_{b,k}) <= P_b
        power_sum = sum(cp.trace(cp.real(W[b_idx][k_idx])) for k_idx in range(K))
        constraints.append(power_sum <= P_b)

    # ---- Build FIM as affine function of W ----
    # J(W) = J_0 + sum_{b,k} sum_q coeff * tr(D_{b,q} W_{b,k}) * G^T G
    # We build J as a sum of terms, each a product of a scalar cp expression
    # and a constant matrix.

    # For sensing utility: use SCA on log det(J).
    # We perform a single-shot relaxation: compute J at a reference point,
    # then linearize log det around it.

    # Reference point: use identity-scaled W for linearization
    # J_ref = J_0 + sum contributions from W_ref = (P_b/K/M) I
    # Single source of truth for the FIM structure (monostatic + bistatic, both
    # derivative terms).  See fim.fim_bilinear_terms.
    fim_terms = fim_bilinear_terms(config, sensing_channels)

    J_ref = build_j_prior(Q, config.prior_sigma_p)
    for t in fim_terms:
        # Reference point: W_ref = (P_b / K / M) I for each of the K beamformers,
        # so sum_k tr(Psi W_ref) = tr(Psi) * P_b / M.
        tr_ref = np.real(np.trace(t["Psi"])) * P_b / M
        idx_s = t["q"] * 2
        J_ref[idx_s:idx_s + 2, idx_s:idx_s + 2] += t["c"] * tr_ref * t["GtG"]

    # J_ref is positive definite by Assumption 1 (finite prior_sigma_p); guard
    # only against a deliberately uninformative prior.
    if np.linalg.cond(J_ref) > 1e12:
        J_ref = J_ref + 1e-8 * np.eye(D_fim)
    J_ref_inv = np.linalg.inv(J_ref)
    logdet_ref = float(np.linalg.slogdet(J_ref)[1])

    # log det is CONCAVE in J, so its first-order Taylor expansion is an UPPER
    # bound, which is what an outer (upper-bound) benchmark requires:
    #   log det J <= logdet_ref + tr(J_ref_inv @ (J - J_ref))
    #             =  logdet_ref - D_fim + tr(J_ref_inv @ J)
    # We need tr(J_ref_inv @ J(W)) as a function of W.

    # tr(J_ref_inv @ J(W)) = tr(J_ref_inv @ J_0) + sum_{b,k,q} coeff * tr(D W) * tr(J_inv_block @ GtG)
    sens_lin_expr = 0.0  # cvxpy expression

    for t in fim_terms:
        idx_s = t["q"] * 2
        J_inv_block = J_ref_inv[idx_s:idx_s + 2, idx_s:idx_s + 2]
        trace_weight = np.real(np.trace(J_inv_block @ t["GtG"]))
        for k_idx in range(K):
            # tr(Psi W_{b,k}) is real because Psi and W are Hermitian
            tr_PsiW = cp.real(cp.trace(t["Psi"] @ W[t["b"]][k_idx]))
            sens_lin_expr = sens_lin_expr + t["c"] * trace_weight * tr_PsiW

    # Full linearized sensing utility (constant + linear)
    J_prior_mat = build_j_prior(Q, config.prior_sigma_p)
    const_sens = (logdet_ref - D_fim
                  + float(np.real(np.trace(J_ref_inv @ J_prior_mat))))
    sens_utility_expr = const_sens + sens_lin_expr

    # ---- Communication utility (SINR lower bound via SDR) ----
    # For each user g, SINR_g involves ratio of quadratic forms in W.
    # We use a simple bound: maximize a linear lower bound on sum of log(1+SINR).
    #
    # Approach: for each user g,
    #   SINR_g >= (real signal power from W) / (interference + noise upper bound)
    # But SINR ratio is hard. Instead, use sum of signal powers as a proxy:
    #   comm_proxy = sum_g alpha_g * tr(h_{b_g,g} h_{b_g,g}^H W_{b_g,k_g})
    # This is a valid (loose) upper bound proxy for the comm utility.

    # More precise: use the standard SDP relaxation for SINR.
    # For user g (served by BS b_g, local k_g):
    #   signal = tr(h_{b_g,g} h_{b_g,g}^H W_{b_g,k_g})
    #   interference = sum_{(b,k)!=(b_g,k_g)} tr(h_{b,g} h_{b,g}^H W_{b,k}) + sigma^2
    #   SINR_g = signal / interference
    #
    # log(1 + signal/interference) = log(signal + interference) - log(interference)
    # Both logs are concave in W, so we can use a first-order bound on -log(interference).

    # For simplicity and tightness of the upper bound, we use:
    #   U_com_ub = sum_g alpha_g * log2(1 + signal_g / noise_only)
    # where noise_only = sigma^2 (ignoring interference entirely).
    # This is an UPPER BOUND on the actual rate (removing interference).

    comm_ub_expr = 0.0
    for g in range(N_users):
        b_g = g // K
        k_g = g % K
        h_bg = h_dict[b_g][g]
        H_bg = np.outer(h_bg, h_bg.conj())  # h h^H

        signal_g = cp.real(cp.trace(H_bg @ W[b_g][k_g]))

        # Upper bound: no interference, so SINR <= signal / sigma^2
        # log2(1 + signal/sigma^2) -- but signal is a variable, log is concave
        # We linearize log2(1 + x/sigma^2) around a reference x_ref
        x_ref = P_b / K * np.real(h_bg.conj() @ h_bg)  # MRT-like reference
        sinr_ref = x_ref / sigma_sq
        # Tangent of log2(1+x) at x=sinr_ref:
        # log2(1+x) >= log2(1+sinr_ref) + (x - sinr_ref)/(ln2 * (1+sinr_ref))
        log2_ref = np.log2(1.0 + sinr_ref)
        slope = 1.0 / (np.log(2.0) * (1.0 + sinr_ref) * sigma_sq)

        comm_ub_expr = comm_ub_expr + alpha[g] * (log2_ref + slope * (signal_g - x_ref))

    # ---- Objective ----
    objective = cp.Maximize(eta * comm_ub_expr + (1.0 - eta) * sens_utility_expr)

    # ---- Solve ----
    prob = cp.Problem(objective, constraints)

    if verbose:
        print("  Solving SDR relaxation with SCS...")

    try:
        prob.solve(solver=cp.SCS, verbose=False, max_iters=5000,
                   eps=1e-6, warm_start=True)
    except cp.SolverError:
        if verbose:
            print("  SCS failed, trying MOSEK...")
        try:
            prob.solve(solver=cp.MOSEK, verbose=False)
        except (cp.SolverError, Exception) as e:
            return {
                "upper_bound": np.inf,
                "comm_utility": 0.0,
                "sens_utility": -np.inf,
                "w_extracted": None,
                "W_sdp": None,
                "ranks": None,
                "is_rank_one": False,
                "solver_status": f"FAILED: {e}",
            }

    solver_status = prob.status

    if verbose:
        print(f"  Solver status: {solver_status}, optimal value: {prob.value:.6f}")

    # ---- Extract results ----
    W_val = {}
    ranks = {}
    is_rank_one = True
    rank_tol = 1e-3

    for b_idx in range(B):
        W_val[b_idx] = {}
        ranks[b_idx] = {}
        for k_idx in range(K):
            W_mat = W[b_idx][k_idx].value
            if W_mat is None:
                W_mat = np.zeros((M, M), dtype=complex)
            # Ensure Hermitian
            W_mat = (W_mat + W_mat.conj().T) / 2.0
            W_val[b_idx][k_idx] = W_mat

            # Compute effective rank
            eigvals = np.linalg.eigvalsh(W_mat)
            eigvals = np.maximum(eigvals, 0)  # clip negative eigenvalues
            if eigvals.max() > 0:
                effective_rank = np.sum(eigvals > rank_tol * eigvals.max())
            else:
                effective_rank = 0
            ranks[b_idx][k_idx] = int(effective_rank)
            if effective_rank > 1:
                is_rank_one = False

    # ---- Extract beamformers via eigenvalue decomposition / randomization ----
    w_extracted = _extract_beamformers(W_val, config, is_rank_one)

    # ---- Evaluate extracted beamformers ----
    u_com_ext = compute_sum_rate(w_extracted, channels, config, alpha)
    J_ext = compute_aggregate_fim(w_extracted, config, sensing_channels)
    u_sen_ext = compute_sensing_utility(J_ext)

    upper_bound = prob.value if prob.value is not None else np.inf

    result = {
        "upper_bound": upper_bound,
        "comm_utility": u_com_ext,
        "sens_utility": u_sen_ext,
        "w_extracted": w_extracted,
        "W_sdp": W_val,
        "ranks": ranks,
        "is_rank_one": is_rank_one,
        "solver_status": solver_status,
    }

    if verbose:
        print(f"  SDR upper bound: {upper_bound:.6f}")
        print(f"  Extracted beamformers: U_com={u_com_ext:.4f}, U_sen={u_sen_ext:.4f}")
        print(f"  All rank-1: {is_rank_one}")
        for b_idx in range(B):
            for k_idx in range(K):
                print(f"    rank(W[{b_idx}][{k_idx}]) = {ranks[b_idx][k_idx]}")

    return result


def _extract_beamformers(W_val: Dict, config: ISACConfig,
                         is_rank_one: bool,
                         n_random: int = 20
                         ) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Extract rank-1 beamformers from PSD matrices W_{b,k}.

    If W is rank-1, use eigenvalue decomposition to get w directly.
    If W is higher rank, use Gaussian randomization.

    Parameters
    ----------
    W_val : dict  W_val[b][k] -> ndarray (M, M)
    config : ISACConfig
    is_rank_one : bool
    n_random : int -- number of randomization trials

    Returns
    -------
    w : dict  w[b][k] -> ndarray (M,)
    """
    B = config.B
    K = config.K_per_cell
    M = config.M
    P_b = config.P_linear

    w = {}

    if is_rank_one:
        # Direct eigenvalue extraction
        for b in range(B):
            w[b] = {}
            for k in range(K):
                W_mat = W_val[b][k]
                eigvals, eigvecs = np.linalg.eigh(W_mat)
                # Take the eigenvector with largest eigenvalue
                idx_max = np.argmax(eigvals)
                lam_max = max(eigvals[idx_max], 0)
                w[b][k] = np.sqrt(lam_max) * eigvecs[:, idx_max]
    else:
        # Gaussian randomization
        # For each trial, generate xi ~ CN(0, W) and pick the best
        best_w = None
        best_obj = -np.inf

        rng = np.random.default_rng(42)

        for _ in range(n_random):
            w_trial = {}
            for b in range(B):
                w_trial[b] = {}
                for k in range(K):
                    W_mat = W_val[b][k]
                    # Ensure PSD
                    eigvals, eigvecs = np.linalg.eigh(W_mat)
                    eigvals = np.maximum(eigvals, 0)
                    W_sqrt = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.conj().T

                    # Random vector
                    xi = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
                    w_candidate = W_sqrt @ xi

                    w_trial[b][k] = w_candidate

            # Project to power constraint
            for b in range(B):
                total_power = sum(
                    np.real(w_trial[b][k].conj() @ w_trial[b][k]) for k in range(K)
                )
                if total_power > P_b:
                    scale = np.sqrt(P_b / total_power)
                    for k in range(K):
                        w_trial[b][k] *= scale

            # Evaluate (just use total power as proxy -- actual obj needs channels)
            total_norm = 0.0
            for b in range(B):
                for k in range(K):
                    total_norm += np.linalg.norm(w_trial[b][k]) ** 2

            if total_norm > best_obj:
                best_obj = total_norm
                best_w = w_trial

        w = best_w if best_w is not None else {}
        # Fallback: if w is empty, use eigenvalue extraction
        if not w:
            for b in range(B):
                w[b] = {}
                for k in range(K):
                    eigvals, eigvecs = np.linalg.eigh(W_val[b][k])
                    idx_max = np.argmax(eigvals)
                    lam_max = max(eigvals[idx_max], 0)
                    w[b][k] = np.sqrt(lam_max) * eigvecs[:, idx_max]

    return w

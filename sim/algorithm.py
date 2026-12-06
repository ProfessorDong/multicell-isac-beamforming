"""
algorithm.py -- Proximal SCA-WMMSE algorithm for Multi-Cell ISAC Pareto-Optimal Beamforming.

Solves the weighted-sum problem:
    max_w  eta * U_com(w) + (1 - eta) * U_sen(w)
    s.t.   sum_k ||w_{b,k}||^2 <= P_b  for all b

where U_com = sum_g alpha_g log2(1 + SINR_g)  (bits/s/Hz)
      U_sen = log det(J(w))                   (nats)

Also provides an epsilon-constraint formulation:
    max_w  U_com(w)
    s.t.   U_sen(w) >= epsilon,  power constraints

Algorithm per iteration:
  1. WMMSE update: compute MMSE receivers u_g and weights v_g from current w.
  2. Sensing linearization: compute FIM J(w^t), its inverse, and gradient q_{b,k}.
  3. Closed-form beamformer update with proximal regularization:
       Phi_b = eta * sum_g alpha_g v_g |u_g|^2 h_{b,g} h_{b,g}^H + (rho + mu_b) I
       w_{b,k}^{t+1} = Phi_b^{-1} [eta * alpha_g v_g u_g^* h_{b,g}
                                    + (1-eta) * q_{b,k} + rho * w_{b,k}^t]
     mu_b found by bisection on the power constraint.
  4. Convergence check: |obj^{t+1} - obj^t| / |obj^t| < tol.

Data convention:
  - w[b][k]: BS b, local user index k = 0..K_per_cell-1
  - Global user index g = b * K_per_cell + k
  - h[b][g]: channel from BS b to global user g
  - u[g], v[g], alpha[g]: Dict[int, ...] with global user index keys
"""

from typing import Dict, Optional, Tuple

import numpy as np

from .config import ISACConfig
from .fim import (compute_aggregate_fim, compute_sensing_utility,
                  compute_sensing_gradient, compute_crb)
from .wmmse import (wmmse_update, compute_sum_rate, initialise_beamformers,
                    _flat_index)


# =====================================================================
#  Compute total objective
# =====================================================================

def _compute_objective(w, channels, config, sensing_channels, eta, alpha):
    """
    Compute weighted-sum objective: eta * U_com + (1 - eta) * U_sen.

    U_com is in bits/s/Hz (log2), U_sen is in nats (ln).
    The objective combines them with the user-specified eta weighting.
    """
    u_com = compute_sum_rate(w, channels, config, alpha)
    J = compute_aggregate_fim(w, config, sensing_channels)
    u_sen = compute_sensing_utility(J)
    obj = eta * u_com + (1.0 - eta) * u_sen
    return obj, u_com, u_sen


# =====================================================================
#  Bisection-based beamformer update for one BS
# =====================================================================

def _solve_beamformers_for_bs(b, config, channels, w_prev,
                              u, v, alpha, grad_sen,
                              eta, rho):
    """
    Solve the closed-form beamformer update for BS b with bisection on mu_b.

    Phi_b(mu) = eta * sum_g alpha_g v_g |u_g|^2 h_{b,g} h_{b,g}^H + (rho + mu) I

    For local user k (global index g = b*K + k):
      r_{b,k} = eta * alpha_g * v_g * u_g^* * h_{b,g}
                + (1 - eta) * q_{b,k}
                + rho * w_{b,k}^prev

      w_{b,k} = Phi_b(mu)^{-1} r_{b,k}

    Bisection finds mu >= 0 such that sum_k ||w_{b,k}||^2 <= P_b.

    Parameters
    ----------
    b : int -- BS index
    config : ISACConfig
    channels : dict with 'h'
    w_prev : dict  w_prev[b][k] -> ndarray (M,)
    u : dict  u[g] -> complex
    v : dict  v[g] -> float
    alpha : dict  alpha[g] -> float
    grad_sen : dict  grad_sen[b][k] -> ndarray (M,)
    eta : float
    rho : float

    Returns
    -------
    w_b : dict  w_b[k] -> ndarray (M,)
    """
    K = config.K_per_cell
    M = config.M
    N_users = config.B * K
    P_b = config.P_linear
    h = channels["h"]

    # Build the weighted channel covariance (same for all users in this cell)
    Phi_base = np.zeros((M, M), dtype=complex)
    for g in range(N_users):
        coeff = alpha[g] * v[g] * np.abs(u[g]) ** 2
        Phi_base += eta * coeff * np.outer(h[b][g], h[b][g].conj())

    # Build the right-hand-side vectors for each local user
    rhs = {}
    for k_loc in range(K):
        g = _flat_index(b, k_loc, K)
        # Communication term
        r_comm = eta * alpha[g] * v[g] * np.conj(u[g]) * h[b][g]
        # Sensing gradient term
        r_sens = (1.0 - eta) * grad_sen[b][k_loc]
        # Proximal term
        r_prox = rho * w_prev[b][k_loc]
        rhs[k_loc] = r_comm + r_sens + r_prox

    def compute_power(mu):
        """Compute total transmit power for given dual variable mu."""
        Phi = Phi_base + (rho + mu) * np.eye(M)
        try:
            Phi_inv = np.linalg.inv(Phi)
        except np.linalg.LinAlgError:
            return np.inf
        total_power = 0.0
        for k_loc in range(K):
            w_bk = Phi_inv @ rhs[k_loc]
            total_power += np.real(w_bk.conj() @ w_bk)
        return total_power

    # Bisection for mu_b >= 0
    mu_lo = 0.0
    mu_hi = 1.0

    # Ensure mu_hi is large enough
    for _ in range(40):
        if compute_power(mu_hi) <= P_b:
            break
        mu_hi *= 10.0
    else:
        mu_hi = 1e8

    # Check if power constraint already satisfied at mu = 0
    if compute_power(mu_lo) <= P_b:
        mu_opt = 0.0
    else:
        # Bisection
        for _ in range(80):
            mu_mid = (mu_lo + mu_hi) / 2.0
            if compute_power(mu_mid) > P_b:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid
            if mu_hi - mu_lo < 1e-12:
                break
        mu_opt = (mu_lo + mu_hi) / 2.0

    # Final beamformer computation
    Phi = Phi_base + (rho + mu_opt) * np.eye(M)
    Phi_inv = np.linalg.inv(Phi)
    w_b = {}
    for k_loc in range(K):
        w_b[k_loc] = Phi_inv @ rhs[k_loc]

    return w_b


# =====================================================================
#  Main algorithm: Proximal SCA-WMMSE
# =====================================================================

def proximal_sca_wmmse(config: ISACConfig,
                       channels: Dict,
                       sensing_channels: Dict,
                       eta: float = 0.5,
                       alpha: Optional[Dict[int, float]] = None,
                       verbose: bool = False
                       ) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict]:
    """
    Proximal SCA-WMMSE algorithm for the weighted-sum ISAC problem.

    Solves:
        max_w  eta * U_com(w) + (1 - eta) * U_sen(w)
        s.t.   sum_k ||w_{b,k}||^2 <= P_b  for all b

    Per iteration:
      1. WMMSE update: compute u_g, v_g from current w.
      2. Sensing linearization: compute J, J^{-1}, gradient q_{b,k}.
      3. Closed-form beamformer update with proximal regularization and
         bisection for the per-BS power constraint dual variable.

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h' from generate_channels()
    sensing_channels : dict from generate_sensing_channels()
    eta : float in [0, 1]
        Tradeoff parameter. eta=1 is comm-only, eta=0 is sensing-only.
    alpha : Dict[int, float] or None
        Per-user priority weights (indexed by global user index).
        Default: all ones.
    verbose : bool
        Print iteration progress.

    Returns
    -------
    w_opt : dict  w_opt[b][k] -> ndarray (M,)
        Optimized beamformers.
    history : dict with keys:
        'objective'     : list of weighted-sum objective per iteration
        'comm_utility'  : list of U_com (bits/s/Hz) per iteration
        'sens_utility'  : list of U_sen (log det J) per iteration
        'w_norm'        : list of total beamformer norm per iteration
    """
    B = config.B
    K = config.K_per_cell
    M = config.M
    N_users = B * K
    rho = config.rho
    max_iter = config.max_iter
    tol = config.tol

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    # Initialize with MRT beamforming
    w = initialise_beamformers(channels, config)

    # History tracking
    history = {
        "objective": [],
        "comm_utility": [],
        "sens_utility": [],
        "w_norm": [],
    }

    # Compute initial objective
    obj_prev, u_com_prev, u_sen_prev = _compute_objective(
        w, channels, config, sensing_channels, eta, alpha
    )
    _record_history(history, obj_prev, u_com_prev, u_sen_prev, w, config)

    if verbose:
        print(f"  Iter  0: obj={obj_prev:.6f}  U_com={u_com_prev:.4f}  "
              f"U_sen={u_sen_prev:.4f}")

    for iteration in range(1, max_iter + 1):
        # ----------------------------------------------------------
        # Step 1: WMMSE update (compute u_g, v_g)
        # ----------------------------------------------------------
        u, v = wmmse_update(w, channels, config)

        # ----------------------------------------------------------
        # Step 2: Sensing linearization
        # ----------------------------------------------------------
        J = compute_aggregate_fim(w, config, sensing_channels)
        try:
            J_inv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            J_inv = np.linalg.pinv(J)

        grad_sen = compute_sensing_gradient(w, config, sensing_channels, J_inv)

        # ----------------------------------------------------------
        # Step 3: Closed-form beamformer update per BS
        # ----------------------------------------------------------
        w_new = {}
        for b in range(B):
            w_new[b] = _solve_beamformers_for_bs(
                b, config, channels, w, u, v, alpha, grad_sen, eta, rho
            )

        # ----------------------------------------------------------
        # Step 4: Compute new objective and check convergence
        # ----------------------------------------------------------
        w = w_new
        obj_new, u_com_new, u_sen_new = _compute_objective(
            w, channels, config, sensing_channels, eta, alpha
        )
        _record_history(history, obj_new, u_com_new, u_sen_new, w, config)

        if verbose and (iteration % 10 == 0 or iteration <= 5):
            print(f"  Iter {iteration:3d}: obj={obj_new:.6f}  "
                  f"U_com={u_com_new:.4f}  U_sen={u_sen_new:.4f}")

        # Convergence check
        if abs(obj_prev) > 1e-12:
            rel_change = abs(obj_new - obj_prev) / abs(obj_prev)
        else:
            rel_change = abs(obj_new - obj_prev)

        if rel_change < tol and iteration > 5:
            if verbose:
                print(f"  Converged at iteration {iteration} "
                      f"(rel_change={rel_change:.2e})")
            break

        obj_prev = obj_new

    if verbose and iteration == max_iter:
        print(f"  Reached max_iter={max_iter} without convergence.")

    return w, history


def _record_history(history, obj, u_com, u_sen, w, config):
    """Record metrics for this iteration."""
    history["objective"].append(obj)
    history["comm_utility"].append(u_com)
    history["sens_utility"].append(u_sen)

    total_norm = 0.0
    for b in range(config.B):
        for k_loc in range(config.K_per_cell):
            total_norm += np.real(w[b][k_loc].conj() @ w[b][k_loc])
    history["w_norm"].append(total_norm)


# =====================================================================
#  Epsilon-constraint algorithm
# =====================================================================

def epsilon_constraint_algorithm(config: ISACConfig,
                                 channels: Dict,
                                 sensing_channels: Dict,
                                 epsilon: float,
                                 alpha: Optional[Dict[int, float]] = None,
                                 verbose: bool = False
                                 ) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict]:
    """
    Solve the epsilon-constraint ISAC problem:
        max_w  U_com(w)
        s.t.   U_sen(w) >= epsilon,  power constraints

    Uses bisection on the Lagrange multiplier lambda for the sensing constraint.
    For a given lambda, the problem becomes:
        max_w  U_com(w) + lambda * U_sen(w)
    which maps to the weighted-sum formulation with eta = 1 / (1 + lambda).

    The algorithm searches for the smallest lambda such that
    U_sen(w*(lambda)) >= epsilon.

    Parameters
    ----------
    config : ISACConfig
    channels : dict
    sensing_channels : dict
    epsilon : float
        Minimum required sensing utility (log det J).
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    w_opt : dict  w_opt[b][k] -> ndarray (M,)
    result : dict with keys:
        'feasible'       : bool
        'comm_utility'   : float
        'sens_utility'   : float
        'lambda_opt'     : float
        'eta_opt'        : float
        'bisection_trace': list of dicts
    """
    N_users = config.B * config.K_per_cell
    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    # Check feasibility: run sensing-only (eta ~= 0) to get max U_sen
    if verbose:
        print("Epsilon-constraint: checking feasibility...")

    w_sens, hist_sens = proximal_sca_wmmse(
        config, channels, sensing_channels, eta=1e-6, alpha=alpha, verbose=False
    )
    u_sen_max = hist_sens["sens_utility"][-1]

    if epsilon > u_sen_max + 1e-4:
        if verbose:
            print(f"  Infeasible: epsilon={epsilon:.4f} > max U_sen={u_sen_max:.4f}")
        return w_sens, {"feasible": False, "u_sen_max": u_sen_max}

    # Check if comm-only already satisfies the constraint
    w_comm, hist_comm = proximal_sca_wmmse(
        config, channels, sensing_channels, eta=1.0, alpha=alpha, verbose=False
    )
    u_sen_comm = hist_comm["sens_utility"][-1]

    if u_sen_comm >= epsilon - 1e-6:
        if verbose:
            print(f"  Comm-only already satisfies sensing constraint "
                  f"(U_sen={u_sen_comm:.4f} >= {epsilon:.4f})")
        return w_comm, {
            "feasible": True,
            "comm_utility": hist_comm["comm_utility"][-1],
            "sens_utility": u_sen_comm,
            "lambda_opt": 0.0,
            "eta_opt": 1.0,
            "bisection_trace": [],
        }

    # Bisection on lambda in [0, lambda_max]
    # lambda = 0  =>  eta = 1  (comm-only)  =>  U_sen < epsilon
    # lambda large  =>  eta -> 0  (sensing-only)  =>  U_sen >= epsilon
    lam_lo = 0.0
    lam_hi = 100.0

    # Ensure lam_hi yields U_sen >= epsilon
    for attempt in range(20):
        eta_hi = 1.0 / (1.0 + lam_hi)
        w_test, hist_test = proximal_sca_wmmse(
            config, channels, sensing_channels, eta=eta_hi, alpha=alpha, verbose=False
        )
        if hist_test["sens_utility"][-1] >= epsilon - 1e-6:
            break
        lam_hi *= 10.0

    bisection_trace = []

    for bi_iter in range(40):
        lam_mid = (lam_lo + lam_hi) / 2.0
        eta_mid = 1.0 / (1.0 + lam_mid)

        w_mid, hist_mid = proximal_sca_wmmse(
            config, channels, sensing_channels, eta=eta_mid, alpha=alpha, verbose=False
        )
        u_sen_mid = hist_mid["sens_utility"][-1]
        u_com_mid = hist_mid["comm_utility"][-1]

        bisection_trace.append({
            "lambda": lam_mid,
            "eta": eta_mid,
            "u_com": u_com_mid,
            "u_sen": u_sen_mid,
        })

        if verbose and bi_iter % 5 == 0:
            print(f"  Bisection iter {bi_iter}: lambda={lam_mid:.4f}  "
                  f"eta={eta_mid:.4f}  U_sen={u_sen_mid:.4f}  U_com={u_com_mid:.4f}")

        if u_sen_mid < epsilon - 1e-6:
            # Need more sensing => increase lambda (decrease eta)
            lam_lo = lam_mid
        else:
            # Sensing satisfied => try less sensing weight
            lam_hi = lam_mid

        if lam_hi - lam_lo < 1e-4:
            break

    # Final solution at lam_hi (guaranteed to satisfy constraint)
    eta_opt = 1.0 / (1.0 + lam_hi)
    w_opt, hist_opt = proximal_sca_wmmse(
        config, channels, sensing_channels, eta=eta_opt, alpha=alpha, verbose=False
    )

    result = {
        "feasible": True,
        "comm_utility": hist_opt["comm_utility"][-1],
        "sens_utility": hist_opt["sens_utility"][-1],
        "lambda_opt": lam_hi,
        "eta_opt": eta_opt,
        "bisection_trace": bisection_trace,
        "inner_history": hist_opt,
    }

    if verbose:
        print(f"  Result: lambda={lam_hi:.4f}  eta={eta_opt:.4f}  "
              f"U_com={result['comm_utility']:.4f}  U_sen={result['sens_utility']:.4f}")

    return w_opt, result

"""
baselines.py -- Baseline algorithms for Multi-Cell ISAC performance comparison.

Provides:
  1. comm_only_wmmse       : Standard WMMSE (communication only, eta=1)
  2. sensing_only          : Maximize log det(J) under power constraints
  3. heuristic_power_split : Fixed power split between comm and sensing beams
  4. time_sharing          : Time-division between comm-only and sensing-only

Data convention (consistent with wmmse.py and algorithm.py):
  - w[b][k]  : BS b, local user index k = 0..K_per_cell-1
  - h[b][g]  : channel from BS b to global user g
  - u[g], v[g], alpha[g] : Dict[int, ...] indexed by global user index
"""

from typing import Dict, Optional, Tuple
import copy

import numpy as np

from .config import ISACConfig
from .channel import steering_vector
from .fim import (compute_aggregate_fim, compute_sensing_utility,
                  compute_sensing_gradient, compute_crb)
from .wmmse import (wmmse_update, wmmse_beamformer_update, compute_sum_rate,
                    initialise_beamformers, _flat_index)


# =====================================================================
#  Baseline 1: Communication-only WMMSE
# =====================================================================

def comm_only_wmmse(config: ISACConfig,
                    channels: Dict,
                    alpha: Optional[Dict[int, float]] = None,
                    max_iter: Optional[int] = None,
                    verbose: bool = False
                    ) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict]:
    """
    Standard WMMSE algorithm for sum-rate maximization (no sensing objective).

    Equivalent to the proximal_sca_wmmse with eta=1 but uses the direct
    WMMSE alternating update without proximal or sensing terms.

    Algorithm:
      1. Initialize with MRT beamformers.
      2. Repeat:
         a. Compute u_g, v_g (MMSE receivers and weights).
         b. Update beamformers w_{b,k} via closed-form WMMSE update.
      3. Until convergence.

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h'
    alpha : Dict[int, float] or None  -- user priority weights
    max_iter : int or None (default: config.max_iter)
    verbose : bool

    Returns
    -------
    w_opt : dict  w_opt[b][k] -> ndarray (M,)
    history : dict with 'sum_rate' per iteration
    """
    B = config.B
    K = config.K_per_cell
    N_users = B * K

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}
    if max_iter is None:
        max_iter = config.max_iter

    # MRT initialization
    w = initialise_beamformers(channels, config)

    history = {"sum_rate": []}
    rate = compute_sum_rate(w, channels, config, alpha)
    history["sum_rate"].append(rate)

    if verbose:
        print(f"  WMMSE Iter  0: sum_rate={rate:.4f}")

    for iteration in range(1, max_iter + 1):
        # WMMSE auxiliary update
        u, v = wmmse_update(w, channels, config)

        # Beamformer update
        w = wmmse_beamformer_update(w, channels, config, u, v, alpha)

        rate = compute_sum_rate(w, channels, config, alpha)
        history["sum_rate"].append(rate)

        if verbose and (iteration % 10 == 0 or iteration <= 3):
            print(f"  WMMSE Iter {iteration:3d}: sum_rate={rate:.4f}")

        # Convergence check
        if len(history["sum_rate"]) >= 2:
            prev_rate = history["sum_rate"][-2]
            if abs(prev_rate) > 1e-12:
                rel_change = abs(rate - prev_rate) / abs(prev_rate)
            else:
                rel_change = abs(rate - prev_rate)
            if rel_change < config.tol and iteration > 3:
                if verbose:
                    print(f"  WMMSE converged at iteration {iteration}.")
                break

    return w, history


# =====================================================================
#  Baseline 2: Sensing-only
# =====================================================================

def sensing_only(config: ISACConfig,
                 sensing_channels: Dict,
                 max_iter: Optional[int] = None,
                 verbose: bool = False
                 ) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict]:
    """
    Maximize log det(J) under per-BS power constraints (no comm objective).

    Uses projected gradient ascent with backtracking line search:
      w_{b,k}^{t+1} = project_power( w_{b,k}^t + step * q_{b,k}^t )

    where q_{b,k} is the gradient of log det J w.r.t. w_{b,k}^*,
    and project_power scales beamformers to satisfy ||w_b||^2 <= P_b.

    Parameters
    ----------
    config : ISACConfig
    sensing_channels : dict from generate_sensing_channels()
    max_iter : int or None
    verbose : bool

    Returns
    -------
    w_opt : dict  w_opt[b][k] -> ndarray (M,)
    history : dict with 'sens_utility' per iteration
    """
    B = config.B
    K = config.K_per_cell
    M = config.M
    P_b = config.P_linear

    if max_iter is None:
        max_iter = config.max_iter

    # Initialize with random beamformers (no comm channels needed)
    rng = np.random.default_rng(config.seed if config.seed is not None else 0)
    w = {}
    for b in range(B):
        w[b] = {}
        for k_loc in range(K):
            v = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
            w[b][k_loc] = np.sqrt(P_b / K) * v / np.linalg.norm(v)

    history = {"sens_utility": []}
    J = compute_aggregate_fim(w, config, sensing_channels)
    u_sen = compute_sensing_utility(J)
    history["sens_utility"].append(u_sen)

    if verbose:
        print(f"  Sensing-only Iter  0: U_sen={u_sen:.4f}")

    step_size = 0.01

    for iteration in range(1, max_iter + 1):
        # Compute FIM and gradient
        J = compute_aggregate_fim(w, config, sensing_channels)
        try:
            J_inv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            J_inv = np.linalg.pinv(J)

        grad = compute_sensing_gradient(w, config, sensing_channels, J_inv)
        current_utility = compute_sensing_utility(J)

        # Gradient ascent with backtracking line search
        step = step_size
        w_trial = None
        trial_utility = -np.inf

        for _ in range(20):
            w_trial = {}
            for b in range(B):
                w_trial[b] = {}
                for k_loc in range(K):
                    w_trial[b][k_loc] = w[b][k_loc] + step * grad[b][k_loc]

            # Project onto power constraint
            _project_power(w_trial, config)

            J_trial = compute_aggregate_fim(w_trial, config, sensing_channels)
            trial_utility = compute_sensing_utility(J_trial)

            if trial_utility > current_utility - 1e-10:
                break
            step *= 0.5
        else:
            step_size = max(step_size * 0.5, 1e-8)

        w = w_trial
        u_sen = trial_utility
        history["sens_utility"].append(u_sen)

        if verbose and (iteration % 20 == 0 or iteration <= 3):
            print(f"  Sensing-only Iter {iteration:3d}: U_sen={u_sen:.4f}")

        # Convergence
        if len(history["sens_utility"]) >= 2:
            prev = history["sens_utility"][-2]
            if abs(prev) > 1e-12:
                rel_change = abs(u_sen - prev) / abs(prev)
            else:
                rel_change = abs(u_sen - prev)
            if rel_change < config.tol and iteration > 5:
                if verbose:
                    print(f"  Sensing-only converged at iteration {iteration}.")
                break

    return w, history


def _project_power(w, config):
    """
    Project beamformers onto the per-BS power constraint.

    If sum_k ||w_{b,k}||^2 > P_b, scale all beamformers of BS b uniformly.
    Modifies w in place.
    """
    B = config.B
    K = config.K_per_cell
    P_b = config.P_linear

    for b in range(B):
        total_power = sum(
            np.real(w[b][k].conj() @ w[b][k]) for k in range(K)
        )
        if total_power > P_b:
            scale = np.sqrt(P_b / total_power)
            for k in range(K):
                w[b][k] *= scale


# =====================================================================
#  Baseline 3: Heuristic power split
# =====================================================================

def heuristic_power_split(config: ISACConfig,
                          channels: Dict,
                          sensing_channels: Dict,
                          gamma: float = 0.5,
                          alpha: Optional[Dict[int, float]] = None,
                          verbose: bool = False
                          ) -> Tuple[Dict[int, Dict[int, np.ndarray]], float, float]:
    """
    Heuristic ISAC via fixed power splitting.

    Allocate gamma * P_b to communication WMMSE beamformers and
    (1 - gamma) * P_b to dedicated sensing beams (steering vectors
    pointing toward targets).

    The sensing beam is distributed equally among all local user beamformers
    (added on top of the comm beamformer), then projected to meet P_b.

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h'
    sensing_channels : dict from generate_sensing_channels()
    gamma : float in (0, 1)
        Fraction of power allocated to communication.
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    w_combined : dict  w_combined[b][k] -> ndarray (M,)
    u_com : float  -- achievable sum rate (bits/s/Hz)
    u_sen : float  -- sensing utility (log det J)
    """
    B = config.B
    K = config.K_per_cell
    M = config.M
    N_users = B * K
    P_b = config.P_linear

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    Q = config.Q
    phi_arr = sensing_channels["phi"]  # (B, Q)

    # --- Communication part: WMMSE with reduced power gamma * P_b ---
    config_comm = copy.copy(config)
    # Override P_linear for the comm sub-problem
    object.__setattr__(config_comm, 'P_linear', gamma * P_b)

    w_comm, _ = comm_only_wmmse(config_comm, channels, alpha, verbose=False)

    # --- Sensing part: steering beams toward targets ---
    P_sens_per_target = (1.0 - gamma) * P_b / max(Q, 1)

    w_combined = {}
    for b in range(B):
        w_combined[b] = {}

        # Superposition of steering vectors toward all targets
        sens_beam = np.zeros(M, dtype=complex)
        for q in range(Q):
            a_q = steering_vector(M, phi_arr[b, q])
            sens_beam += np.sqrt(P_sens_per_target) * a_q

        # Normalize to have total power (1-gamma)*P_b
        sens_norm = np.linalg.norm(sens_beam)
        if sens_norm > 1e-12:
            sens_beam = sens_beam / sens_norm * np.sqrt((1.0 - gamma) * P_b)

        for k_loc in range(K):
            # Add fraction of sensing beam to each user's beamformer
            w_combined[b][k_loc] = w_comm[b][k_loc] + sens_beam / K

    # Project to ensure power constraint is met
    _project_power(w_combined, config)

    # Evaluate metrics
    u_com = compute_sum_rate(w_combined, channels, config, alpha)
    J = compute_aggregate_fim(w_combined, config, sensing_channels)
    u_sen = compute_sensing_utility(J)

    if verbose:
        print(f"  Heuristic split (gamma={gamma:.2f}): "
              f"U_com={u_com:.4f}  U_sen={u_sen:.4f}")

    return w_combined, u_com, u_sen


# =====================================================================
#  Baseline 4: Time sharing
# =====================================================================

def time_sharing(config: ISACConfig,
                 channels: Dict,
                 sensing_channels: Dict,
                 tau: float = 0.5,
                 alpha: Optional[Dict[int, float]] = None,
                 verbose: bool = False
                 ) -> Tuple[float, float, Dict]:
    """
    Time-sharing baseline: tau fraction for comm-only, (1-tau) for sensing-only.

    The achievable utility pair is:
        U_com_ts = tau * U_com^{comm-only}
        U_sen_ts = (1 - tau) * U_sen^{sens-only}

    This provides a simple inner bound on the Pareto region.

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h'
    sensing_channels : dict
    tau : float in (0, 1)
        Fraction of time allocated to communication.
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    u_com_ts : float  -- time-shared communication utility (bits/s/Hz)
    u_sen_ts : float  -- time-shared sensing utility
    details : dict with 'w_comm', 'w_sens', 'u_com_full', 'u_sen_full'
    """
    N_users = config.B * config.K_per_cell
    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    # Communication-only phase
    w_comm, hist_comm = comm_only_wmmse(config, channels, alpha, verbose=False)
    u_com_full = hist_comm["sum_rate"][-1]

    # Sensing-only phase
    w_sens, hist_sens = sensing_only(config, sensing_channels, verbose=False)
    u_sen_full = hist_sens["sens_utility"][-1]

    # Time-shared utilities
    u_com_ts = tau * u_com_full
    u_sen_ts = (1.0 - tau) * u_sen_full

    if verbose:
        print(f"  Time-sharing (tau={tau:.2f}): "
              f"U_com={u_com_ts:.4f} (full: {u_com_full:.4f})  "
              f"U_sen={u_sen_ts:.4f} (full: {u_sen_full:.4f})")

    details = {
        "w_comm": w_comm,
        "w_sens": w_sens,
        "u_com_full": u_com_full,
        "u_sen_full": u_sen_full,
    }

    return u_com_ts, u_sen_ts, details

"""
pareto.py -- Pareto frontier computation for Multi-Cell ISAC.

Provides functions to:
  1. Sweep the weighted-sum tradeoff parameter eta to trace the Pareto frontier.
  2. Sweep the epsilon-constraint parameter to trace the Pareto frontier.
  3. Extract Pareto-optimal points from a cloud of (U_com, U_sen) pairs.

The Pareto frontier shows the fundamental tradeoff between communication
utility (U_com, bits/s/Hz) and sensing utility (U_sen = log det J).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import ISACConfig
from .algorithm import proximal_sca_wmmse, epsilon_constraint_algorithm
from .fim import compute_aggregate_fim, compute_sensing_utility


# =====================================================================
#  Weighted-sum sweep
# =====================================================================

def sweep_weighted_sum(config: ISACConfig,
                       channels: Dict,
                       sensing_channels: Dict,
                       eta_values: Optional[np.ndarray] = None,
                       alpha: Optional[Dict[int, float]] = None,
                       verbose: bool = False
                       ) -> Dict:
    """
    Sweep eta in [0, 1] to trace the Pareto frontier via the weighted-sum method.

    For each eta:
      - Run proximal_sca_wmmse(eta=eta)
      - Record (U_com, U_sen, eta)

    Parameters
    ----------
    config : ISACConfig
    channels : dict with 'h'
    sensing_channels : dict
    eta_values : ndarray or None
        Array of eta values to sweep. Default: np.linspace(0, 1, 21).
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    result : dict with keys:
        'eta_values'  : ndarray  -- eta values used
        'u_com'       : ndarray  -- communication utility for each eta
        'u_sen'       : ndarray  -- sensing utility for each eta
        'objectives'  : ndarray  -- weighted-sum objective for each eta
        'pareto_points' : ndarray of shape (N_pareto, 2) -- Pareto-optimal (u_com, u_sen)
        'beamformers' : list     -- optimized beamformers for each eta
    """
    if eta_values is None:
        eta_values = np.linspace(0.0, 1.0, 21)

    n_points = len(eta_values)
    u_com_arr = np.zeros(n_points)
    u_sen_arr = np.zeros(n_points)
    obj_arr = np.zeros(n_points)
    beamformers = []

    if verbose:
        print(f"Weighted-sum sweep: {n_points} eta values from "
              f"{eta_values[0]:.3f} to {eta_values[-1]:.3f}")

    for i, eta in enumerate(eta_values):
        if verbose:
            print(f"\n--- eta = {eta:.3f} ({i+1}/{n_points}) ---")

        w_opt, history = proximal_sca_wmmse(
            config, channels, sensing_channels,
            eta=eta, alpha=alpha, verbose=verbose
        )

        u_com_arr[i] = history["comm_utility"][-1]
        u_sen_arr[i] = history["sens_utility"][-1]
        obj_arr[i] = history["objective"][-1]
        beamformers.append(w_opt)

        if verbose:
            print(f"  => U_com={u_com_arr[i]:.4f}, U_sen={u_sen_arr[i]:.4f}")

    # Extract Pareto-optimal points
    points = np.column_stack([u_com_arr, u_sen_arr])
    pareto_mask = _pareto_mask(points)
    pareto_points = points[pareto_mask]

    # Sort Pareto points by U_com (ascending)
    sort_idx = np.argsort(pareto_points[:, 0])
    pareto_points = pareto_points[sort_idx]

    return {
        "eta_values": eta_values,
        "u_com": u_com_arr,
        "u_sen": u_sen_arr,
        "objectives": obj_arr,
        "pareto_points": pareto_points,
        "beamformers": beamformers,
    }


# =====================================================================
#  Epsilon-constraint sweep
# =====================================================================

def sweep_epsilon_constraint(config: ISACConfig,
                             channels: Dict,
                             sensing_channels: Dict,
                             epsilon_values: Optional[np.ndarray] = None,
                             alpha: Optional[Dict[int, float]] = None,
                             verbose: bool = False
                             ) -> Dict:
    """
    Sweep epsilon to trace the Pareto frontier via the epsilon-constraint method.

    For each epsilon:
      - Run epsilon_constraint_algorithm(epsilon=epsilon)
      - Record (U_com, U_sen, epsilon)

    If epsilon_values is not provided, we first determine the range
    [U_sen(comm-only), U_sen(sens-only)] and create 15 evenly spaced values.

    Parameters
    ----------
    config : ISACConfig
    channels : dict
    sensing_channels : dict
    epsilon_values : ndarray or None
    alpha : Dict[int, float] or None
    verbose : bool

    Returns
    -------
    result : dict with keys:
        'epsilon_values' : ndarray
        'u_com'          : ndarray
        'u_sen'          : ndarray
        'feasible'       : ndarray of bool
        'pareto_points'  : ndarray (N_pareto, 2)
    """
    N_users = config.B * config.K_per_cell
    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    if epsilon_values is None:
        # Determine range by running comm-only and sensing-only
        if verbose:
            print("Determining epsilon range...")

        # Comm-only sensing utility
        w_comm, hist_comm = proximal_sca_wmmse(
            config, channels, sensing_channels, eta=1.0, alpha=alpha, verbose=False
        )
        u_sen_min = hist_comm["sens_utility"][-1]

        # Sensing-only sensing utility
        w_sens, hist_sens = proximal_sca_wmmse(
            config, channels, sensing_channels, eta=1e-6, alpha=alpha, verbose=False
        )
        u_sen_max = hist_sens["sens_utility"][-1]

        if verbose:
            print(f"  U_sen range: [{u_sen_min:.4f}, {u_sen_max:.4f}]")

        # Create epsilon values within the feasible range
        epsilon_values = np.linspace(u_sen_min, u_sen_max, 15)

    n_points = len(epsilon_values)
    u_com_arr = np.zeros(n_points)
    u_sen_arr = np.zeros(n_points)
    feasible_arr = np.zeros(n_points, dtype=bool)

    if verbose:
        print(f"Epsilon-constraint sweep: {n_points} epsilon values")

    for i, eps in enumerate(epsilon_values):
        if verbose:
            print(f"\n--- epsilon = {eps:.4f} ({i+1}/{n_points}) ---")

        w_opt, result = epsilon_constraint_algorithm(
            config, channels, sensing_channels,
            epsilon=eps, alpha=alpha, verbose=verbose
        )

        feasible_arr[i] = result.get("feasible", False)
        if feasible_arr[i]:
            u_com_arr[i] = result["comm_utility"]
            u_sen_arr[i] = result["sens_utility"]
        else:
            u_com_arr[i] = 0.0
            u_sen_arr[i] = eps

        if verbose:
            status = "feasible" if feasible_arr[i] else "INFEASIBLE"
            print(f"  => {status}: U_com={u_com_arr[i]:.4f}, U_sen={u_sen_arr[i]:.4f}")

    # Extract Pareto points from feasible solutions
    feasible_idx = np.where(feasible_arr)[0]
    if len(feasible_idx) > 0:
        points = np.column_stack([u_com_arr[feasible_idx], u_sen_arr[feasible_idx]])
        pareto_mask = _pareto_mask(points)
        pareto_points = points[pareto_mask]
        sort_idx = np.argsort(pareto_points[:, 0])
        pareto_points = pareto_points[sort_idx]
    else:
        pareto_points = np.empty((0, 2))

    return {
        "epsilon_values": epsilon_values,
        "u_com": u_com_arr,
        "u_sen": u_sen_arr,
        "feasible": feasible_arr,
        "pareto_points": pareto_points,
    }


# =====================================================================
#  Pareto frontier extraction
# =====================================================================

def compute_pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    Extract Pareto-optimal points from a set of (u_com, u_sen) pairs.

    A point (u_com, u_sen) is Pareto-optimal if no other point dominates it,
    i.e., no other point has both u_com' >= u_com and u_sen' >= u_sen with
    at least one strict inequality.

    Parameters
    ----------
    points : ndarray of shape (N, 2)
        Each row is (u_com, u_sen).

    Returns
    -------
    pareto_points : ndarray of shape (N_pareto, 2)
        Pareto-optimal points, sorted by u_com (ascending).
    """
    mask = _pareto_mask(points)
    pareto = points[mask]
    sort_idx = np.argsort(pareto[:, 0])
    return pareto[sort_idx]


def _pareto_mask(points: np.ndarray) -> np.ndarray:
    """
    Boolean mask identifying Pareto-optimal points (maximization).

    Parameters
    ----------
    points : ndarray (N, D)

    Returns
    -------
    mask : ndarray (N,) of bool
    """
    N = len(points)
    is_pareto = np.ones(N, dtype=bool)

    for i in range(N):
        if not is_pareto[i]:
            continue
        for j in range(N):
            if i == j:
                continue
            # Check if point j dominates point i
            if np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                is_pareto[i] = False
                break

    return is_pareto

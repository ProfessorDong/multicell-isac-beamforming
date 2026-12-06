"""
wmmse.py -- Weighted Minimum Mean Square Error (WMMSE) updates for
            multi-cell downlink MIMO communication.

Implements the classical WMMSE algorithm (Shi et al., IEEE TSP 2011) adapted
to the multi-cell ISAC setting where beamformers w[b][k] are shared with the
sensing subsystem.

User indexing convention
------------------------
  - Each cell b = 0, ..., B-1 has K_per_cell local users indexed k = 0, ..., K-1.
  - The *flat* (global) user index is  idx = b * K_per_cell + k.
  - User idx is served by BS  b_idx = idx // K_per_cell.
  - Channels h[b][idx] is the M-dimensional channel from BS b to global user idx.

WMMSE variables
---------------
  u[idx]  : scalar MMSE receive filter for global user idx  (complex)
  e[idx]  : MSE for global user idx                         (real, positive)
  v[idx]  : MSE weight = 1 / e_idx                          (real, positive)

Throughout, beamformers are stored as  w[b][k]  (local per-cell indexing)
with  k = 0, ..., K_per_cell-1.  The corresponding global user index is
idx = b * K_per_cell + k.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from .config import ISACConfig


# =====================================================================
#  Helper: flat <-> (cell, local) index mapping
# =====================================================================

def _flat_index(b: int, k: int, K: int) -> int:
    """Convert (cell b, local user k) to flat global user index."""
    return b * K + k


def _cell_local(idx: int, K: int) -> Tuple[int, int]:
    """Convert flat global user index to (cell b, local user k)."""
    return divmod(idx, K)


# =====================================================================
#  MMSE receiver
# =====================================================================

def compute_mmse_receiver(w: Dict[int, Dict[int, np.ndarray]],
                          channels: Dict,
                          config: ISACConfig
                          ) -> Dict[int, complex]:
    """
    Compute the scalar MMSE receive filter for each user.

    .. math::
        u_{g} = \\frac{
            \\mathbf{h}_{b_g, g}^H \\mathbf{w}_{b_g, k_g}
        }{
            \\sum_{b=0}^{B-1} \\sum_{k=0}^{K-1}
            |\\mathbf{h}_{b, g}^H \\mathbf{w}_{b, k}|^2
            + \\sigma^2
        }

    Parameters
    ----------
    w        : dict  w[b][k] -> ndarray (M,)   -- beamformers (local indexing)
    channels : dict  from generate_channels();  key 'h': h[b][idx] -> ndarray (M,)
    config   : ISACConfig

    Returns
    -------
    u : dict  u[idx] -> complex scalar   (idx is global user index)
    """
    h = channels["h"]
    B = config.B
    K = config.K_per_cell
    sigma_sq = config.noise_power
    N_users = B * K

    u: Dict[int, complex] = {}

    for idx in range(N_users):
        b_serve, k_serve = _cell_local(idx, K)

        # Desired signal term
        desired = h[b_serve][idx].conj() @ w[b_serve][k_serve]

        # Total received power (signal + all interference from every BS / user)
        total_power = 0.0
        for b in range(B):
            for k in range(K):
                val = h[b][idx].conj() @ w[b][k]
                total_power += np.abs(val) ** 2

        u[idx] = desired / (total_power + sigma_sq)

    return u


# =====================================================================
#  MSE computation
# =====================================================================

def compute_mse(w: Dict[int, Dict[int, np.ndarray]],
                u: Dict[int, complex],
                channels: Dict,
                config: ISACConfig
                ) -> Dict[int, float]:
    """
    Compute the MSE for each user given receivers u and beamformers w.

    .. math::
        e_g = |u_g|^2 \\left(
            \\sum_{b,k} |\\mathbf{h}_{b,g}^H \\mathbf{w}_{b,k}|^2
            + \\sigma^2
        \\right)
        - 2 \\Re\\{u_g^* \\mathbf{h}_{b_g,g}^H \\mathbf{w}_{b_g,k_g}\\} + 1

    Parameters
    ----------
    w, u, channels, config : as described in module docstring.

    Returns
    -------
    e : dict  e[idx] -> float   (MSE, clipped to >= 1e-30)
    """
    h = channels["h"]
    B = config.B
    K = config.K_per_cell
    sigma_sq = config.noise_power
    N_users = B * K

    e: Dict[int, float] = {}

    for idx in range(N_users):
        b_serve, k_serve = _cell_local(idx, K)

        # Total received power
        total_power = 0.0
        for b in range(B):
            for k in range(K):
                val = h[b][idx].conj() @ w[b][k]
                total_power += np.abs(val) ** 2

        # Desired signal
        desired = h[b_serve][idx].conj() @ w[b_serve][k_serve]

        mse = (np.abs(u[idx]) ** 2 * (total_power + sigma_sq)
               - 2.0 * np.real(np.conj(u[idx]) * desired)
               + 1.0)

        # Clip to avoid tiny negative values from floating-point arithmetic
        e[idx] = max(float(np.real(mse)), 1e-30)

    return e


# =====================================================================
#  MSE weight
# =====================================================================

def compute_mse_weight(e: Dict[int, float]) -> Dict[int, float]:
    """
    Compute the optimal MSE weight:  v_idx = 1 / e_idx.

    Parameters
    ----------
    e : dict  e[idx] -> float   (positive MSE values)

    Returns
    -------
    v : dict  v[idx] -> float   (positive MSE weights)
    """
    v: Dict[int, float] = {}
    for idx, e_val in e.items():
        v[idx] = 1.0 / e_val
    return v


# =====================================================================
#  SINR
# =====================================================================

def compute_sinr(w: Dict[int, Dict[int, np.ndarray]],
                 channels: Dict,
                 config: ISACConfig
                 ) -> Dict[int, float]:
    """
    Compute the SINR for every user.

    .. math::
        \\mathrm{SINR}_g =
        \\frac{|\\mathbf{h}_{b_g,g}^H \\mathbf{w}_{b_g,k_g}|^2}
             {\\sum_{(b,k) \\neq (b_g,k_g)} |\\mathbf{h}_{b,g}^H \\mathbf{w}_{b,k}|^2
              + \\sigma^2}

    Parameters
    ----------
    w, channels, config : as above.

    Returns
    -------
    sinr : dict  sinr[idx] -> float   (linear scale)
    """
    h = channels["h"]
    B = config.B
    K = config.K_per_cell
    sigma_sq = config.noise_power
    N_users = B * K

    sinr: Dict[int, float] = {}

    for idx in range(N_users):
        b_serve, k_serve = _cell_local(idx, K)

        sig_power = np.abs(h[b_serve][idx].conj() @ w[b_serve][k_serve]) ** 2

        interf_plus_noise = sigma_sq
        for b in range(B):
            for k in range(K):
                if b == b_serve and k == k_serve:
                    continue
                interf_plus_noise += np.abs(h[b][idx].conj() @ w[b][k]) ** 2

        sinr[idx] = float(sig_power / interf_plus_noise)

    return sinr


# =====================================================================
#  Sum rate
# =====================================================================

def compute_sum_rate(w: Dict[int, Dict[int, np.ndarray]],
                     channels: Dict,
                     config: ISACConfig,
                     alpha: Optional[Dict[int, float]] = None
                     ) -> float:
    """
    Weighted sum rate (bits/s/Hz).

    .. math::
        R = \\sum_g \\alpha_g \\log_2(1 + \\mathrm{SINR}_g)

    Parameters
    ----------
    w        : beamformers
    channels : channel dict
    config   : ISACConfig
    alpha    : optional per-user weights (dict idx -> float); defaults to 1 for all.

    Returns
    -------
    rate : float  -- weighted sum rate [bits/s/Hz]
    """
    sinr = compute_sinr(w, channels, config)
    N_users = config.B * config.K_per_cell

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    rate = 0.0
    for idx in range(N_users):
        rate += alpha[idx] * np.log2(1.0 + sinr[idx])

    return rate


# =====================================================================
#  Full WMMSE update (one iteration)
# =====================================================================

def wmmse_update(w: Dict[int, Dict[int, np.ndarray]],
                 channels: Dict,
                 config: ISACConfig
                 ) -> Tuple[Dict[int, complex], Dict[int, float]]:
    """
    Perform one full WMMSE iteration: compute u (receivers), then e (MSE),
    then v = 1/e (MSE weights).

    This corresponds to the *inner-loop* variable update of the WMMSE algorithm.
    The beamformer update step is handled separately by the outer Proximal
    SCA-WMMSE algorithm module.

    Parameters
    ----------
    w        : dict  w[b][k] -> ndarray (M,)
    channels : dict  from generate_channels()
    config   : ISACConfig

    Returns
    -------
    u : dict  u[idx] -> complex   -- MMSE receivers
    v : dict  v[idx] -> float     -- MSE weights (v = 1/e)
    """
    u = compute_mmse_receiver(w, channels, config)
    e = compute_mse(w, u, channels, config)
    v = compute_mse_weight(e)
    return u, v


# =====================================================================
#  WMMSE gradient w.r.t. beamformers
# =====================================================================

def compute_wmmse_gradient(w: Dict[int, Dict[int, np.ndarray]],
                           u: Dict[int, complex],
                           v: Dict[int, float],
                           channels: Dict,
                           config: ISACConfig
                           ) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Gradient of the WMMSE surrogate objective w.r.t. each beamformer w_{b,k}.

    The WMMSE surrogate (to be *minimised*) for fixed u, v is:

    .. math::
        f(\\mathbf{w}) = \\sum_g \\bigl[ v_g \\, e_g(\\mathbf{w}, u_g) - \\ln v_g \\bigr]

    Its Wirtinger derivative w.r.t. w_{b,k}^* is:

    .. math::
        \\nabla_{\\mathbf{w}_{b,k}^*} f
        = \\underbrace{\\left(
            \\sum_g v_g |u_g|^2 \\mathbf{h}_{b,g} \\mathbf{h}_{b,g}^H
          \\right)}_{\\boldsymbol{\\Phi}_b} \\mathbf{w}_{b,k}
        \\;-\\; v_{g_k} u_{g_k}^* \\mathbf{h}_{b,g_k}

    where g_k = b K + k is the global index of the user served by w_{b,k}.

    Parameters
    ----------
    w, u, v, channels, config : as above.

    Returns
    -------
    grad : dict  grad[b][k] -> ndarray (M,), complex
        Gradient of the WMMSE surrogate w.r.t. w_{b,k}^*.
    """
    h = channels["h"]
    B = config.B
    K = config.K_per_cell
    M = config.M
    N_users = B * K

    # Precompute per-BS aggregate covariance matrix:
    #   Phi_b = sum_g v_g |u_g|^2  h_{b,g} h_{b,g}^H
    Phi: Dict[int, np.ndarray] = {}
    for b in range(B):
        Phi[b] = np.zeros((M, M), dtype=np.complex128)
        for idx in range(N_users):
            coeff = v[idx] * np.abs(u[idx]) ** 2
            Phi[b] += coeff * np.outer(h[b][idx], h[b][idx].conj())

    grad: Dict[int, Dict[int, np.ndarray]] = {}
    for b in range(B):
        grad[b] = {}
        for k in range(K):
            idx_k = _flat_index(b, k, K)

            # Interference / self-signal term
            g = Phi[b] @ w[b][k]

            # Desired-signal term (subtracted because we minimise f)
            g -= v[idx_k] * np.conj(u[idx_k]) * h[b][idx_k]

            grad[b][k] = g

    return grad


# =====================================================================
#  WMMSE closed-form beamformer update (comm-only, with bisection)
# =====================================================================

def wmmse_beamformer_update(w: Dict[int, Dict[int, np.ndarray]],
                            channels: Dict,
                            config: ISACConfig,
                            u: Dict[int, complex],
                            v: Dict[int, float],
                            alpha: Optional[Dict[int, float]] = None
                            ) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Closed-form beamformer update for the communication-only WMMSE sub-problem.

    For each BS b, the per-BS sub-problem is:

    .. math::
        \\min_{\\{\\mathbf{w}_{b,k}\\}} \\sum_g \\alpha_g v_g e_g
        \\quad \\text{s.t.} \\quad \\sum_k \\|\\mathbf{w}_{b,k}\\|^2 \\le P_b

    The KKT solution is:

    .. math::
        \\mathbf{w}_{b,k} = (\\boldsymbol{\\Phi}_b + \\mu_b \\mathbf{I})^{-1}
        \\alpha_{g_k} v_{g_k} u_{g_k}^* \\mathbf{h}_{b,g_k}

    where mu_b >= 0 is the dual variable for the power constraint, found via
    bisection.

    Parameters
    ----------
    w        : current beamformers (used only for structure, not values)
    channels : dict from generate_channels()
    config   : ISACConfig
    u        : dict u[idx] -> complex
    v        : dict v[idx] -> float
    alpha    : dict alpha[idx] -> float; defaults to 1 for all users

    Returns
    -------
    w_new : dict  w_new[b][k] -> ndarray (M,)
    """
    B = config.B
    K = config.K_per_cell
    M = config.M
    N_users = B * K
    h = channels["h"]
    P_b = config.P_linear

    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    w_new: Dict[int, Dict[int, np.ndarray]] = {}

    for b in range(B):
        w_new[b] = {}

        # Build Phi_b (without the dual variable regularisation)
        Phi_base = np.zeros((M, M), dtype=np.complex128)
        for idx in range(N_users):
            coeff = alpha[idx] * v[idx] * np.abs(u[idx]) ** 2
            Phi_base += coeff * np.outer(h[b][idx], h[b][idx].conj())

        # Right-hand side vectors for each local user in cell b
        rhs: Dict[int, np.ndarray] = {}
        for k in range(K):
            g = _flat_index(b, k, K)
            rhs[k] = alpha[g] * v[g] * np.conj(u[g]) * h[b][g]

        # Bisection for the dual variable mu_b
        def _compute_power(mu: float) -> float:
            Phi = Phi_base + mu * np.eye(M)
            Phi_inv = np.linalg.inv(Phi)
            power = 0.0
            for k in range(K):
                wk = Phi_inv @ rhs[k]
                power += np.real(wk.conj() @ wk)
            return power

        mu_lo = 0.0
        mu_hi = 1e3

        # Ensure upper bound is sufficiently large
        while _compute_power(mu_hi) > P_b:
            mu_hi *= 10.0
            if mu_hi > 1e15:
                break

        # Check if constraint is already inactive at mu = 0
        if _compute_power(mu_lo + 1e-12) <= P_b:
            mu_opt = 0.0
        else:
            # Bisection search (60 iterations gives ~1e-18 precision)
            for _ in range(60):
                mu_mid = 0.5 * (mu_lo + mu_hi)
                if _compute_power(mu_mid) > P_b:
                    mu_lo = mu_mid
                else:
                    mu_hi = mu_mid
            mu_opt = 0.5 * (mu_lo + mu_hi)

        # Final beamformer computation
        Phi = Phi_base + mu_opt * np.eye(M)
        Phi_inv = np.linalg.inv(Phi)
        for k in range(K):
            w_new[b][k] = Phi_inv @ rhs[k]

    return w_new


# =====================================================================
#  Utility: initialise beamformers (MRT)
# =====================================================================

def initialise_beamformers(channels: Dict,
                           config: ISACConfig
                           ) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Initialise beamformers using matched-filter / MRT with equal power allocation.

    .. math::
        \\mathbf{w}_{b,k} = \\sqrt{\\frac{P_b}{K}}
        \\frac{\\mathbf{h}_{b, g_k}}{\\|\\mathbf{h}_{b, g_k}\\|}

    Parameters
    ----------
    channels : dict from generate_channels()
    config   : ISACConfig

    Returns
    -------
    w : dict  w[b][k] -> ndarray (M,)
    """
    h = channels["h"]
    B = config.B
    K = config.K_per_cell
    P_per_user = config.P_linear / K

    w: Dict[int, Dict[int, np.ndarray]] = {}
    for b in range(B):
        w[b] = {}
        for k in range(K):
            idx = _flat_index(b, k, K)
            h_bk = h[b][idx]
            norm = np.linalg.norm(h_bk)
            if norm < 1e-30:
                # Fallback: random unit-norm vector
                h_bk = np.ones(config.M, dtype=np.complex128)
                norm = np.linalg.norm(h_bk)
            w[b][k] = np.sqrt(P_per_user) * h_bk / norm

    return w


# =====================================================================
#  Utility: check per-BS power constraint
# =====================================================================

def check_power_constraint(w: Dict[int, Dict[int, np.ndarray]],
                           config: ISACConfig,
                           verbose: bool = False
                           ) -> bool:
    """
    Verify that sum_k ||w_{b,k}||^2 <= P_b for every BS b.

    Parameters
    ----------
    w       : beamformers
    config  : ISACConfig
    verbose : if True, print per-BS power usage

    Returns
    -------
    feasible : bool  -- True if all BSs satisfy their power constraint.
    """
    B = config.B
    K = config.K_per_cell
    feasible = True
    for b in range(B):
        power_b = sum(np.linalg.norm(w[b][k]) ** 2 for k in range(K))
        if verbose:
            print(f"  BS {b}: power = {10.0 * np.log10(power_b) + 30.0:.2f} dBm "
                  f"(limit {config.P_dBm:.1f} dBm)")
        if power_b > config.P_linear * (1.0 + 1e-6):
            feasible = False
    return feasible


# =====================================================================
#  Quick self-test
# =====================================================================

if __name__ == "__main__":
    from .config import make_config
    from .channel import generate_channels

    cfg = make_config(seed=42, B=2, M=16, K_per_cell=4)
    rng = np.random.default_rng(cfg.seed)
    ch = generate_channels(cfg, rng=rng)

    # Initialise beamformers (MRT)
    w = initialise_beamformers(ch, cfg)
    print("Power constraint satisfied:", check_power_constraint(w, cfg, verbose=True))

    # Compute SINR and sum rate
    sinr = compute_sinr(w, ch, cfg)
    rate = compute_sum_rate(w, ch, cfg)
    print(f"\nPer-user SINR (dB):")
    for idx in sorted(sinr.keys()):
        print(f"  User {idx}: {10.0 * np.log10(max(sinr[idx], 1e-30)):.2f} dB")
    print(f"\nSum rate: {rate:.4f} bits/s/Hz")

    # One WMMSE iteration
    u, v = wmmse_update(w, ch, cfg)
    print(f"\nWMMSE weights v:")
    for idx in sorted(v.keys()):
        print(f"  v[{idx}] = {v[idx]:.4f}")

    # WMMSE gradient
    grad = compute_wmmse_gradient(w, u, v, ch, cfg)
    for b in grad:
        for k in grad[b]:
            print(f"||wmmse_grad[{b}][{k}]|| = {np.linalg.norm(grad[b][k]):.6e}")

    # WMMSE beamformer update (comm-only)
    w_new = wmmse_beamformer_update(w, ch, cfg, u, v)
    print("\nAfter WMMSE beamformer update:")
    print("Power constraint satisfied:", check_power_constraint(w_new, cfg, verbose=True))
    rate_new = compute_sum_rate(w_new, ch, cfg)
    print(f"Sum rate: {rate_new:.4f} bits/s/Hz")

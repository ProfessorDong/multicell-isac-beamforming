"""
channel.py -- Channel generation for Multi-Cell ISAC simulation.

Provides:
  1. 3GPP UMa path-loss model (LOS / NLOS).
  2. Communication channel generation (Rayleigh fading, NLOS).
  3. ULA steering vectors and their angular derivatives.
  4. Sensing channel generation (Rician fading with Swerling-I RCS).

Convention
----------
  - Half-wavelength-spaced ULA assumed (d = lambda/2).
  - Steering vectors are normalised by 1/sqrt(M).
  - All channels include the large-scale path loss.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from .config import (ISACConfig, generate_user_positions,
                     generate_target_positions, wrap_to_pi)


# =====================================================================
#  Path loss
# =====================================================================

def compute_path_loss(d_3d: float, fc_GHz: float,
                      model: str = "3gpp_uma") -> float:
    """
    Compute path loss in dB for a given 3-D distance and carrier frequency.

    Parameters
    ----------
    d_3d   : float
        3-D distance between transmitter and receiver [m].  Clipped to >= 1 m.
    fc_GHz : float
        Carrier frequency in GHz.
    model  : str
        ``'3gpp_uma'`` (default).  Sub-models selected by appending ``'_los'``
        or ``'_nlos'``.

    Returns
    -------
    PL_dB : float
        Path loss in dB (positive value; received power = Tx power - PL_dB).

    Notes
    -----
    3GPP UMa simplified models (TR 38.901 inspired, no shadow fading):

    * **NLOS** : PL = 32.4 + 20 log10(fc_GHz) + 30 log10(d_3d)
    * **LOS**  : PL = 32.4 + 20 log10(fc_GHz) + 21 log10(d_3d)
    """
    d_3d = max(d_3d, 1.0)  # guard against log(0)

    base = model.lower().replace("3gpp_uma", "").strip("_")

    if base == "los":
        PL_dB = 32.4 + 20.0 * np.log10(fc_GHz) + 21.0 * np.log10(d_3d)
    else:
        # default to NLOS
        PL_dB = 32.4 + 20.0 * np.log10(fc_GHz) + 30.0 * np.log10(d_3d)

    return PL_dB


# =====================================================================
#  Steering vectors (ULA, half-wavelength spacing)
# =====================================================================

def steering_vector(M: int, phi: float) -> np.ndarray:
    """
    ULA steering vector for angle-of-arrival *phi* (measured from broadside).

    The array phase reference is placed at the array centroid, i.e. the element
    indices are ``n = -(M-1)/2, ..., (M-1)/2``:

    .. math::
        \\mathbf{a}(\\phi) = \\frac{1}{\\sqrt{M}}
        \\left[ e^{j\\pi n \\sin\\phi} \\right]_{n=-(M-1)/2}^{(M-1)/2}

    Centering makes :math:`\\mathbf{a}^H \\dot{\\mathbf{a}} = 0`, which removes the
    transmit/receive cross term from the Fisher information.  An uncentered
    reference (``n = 0..M-1``) leaves ``a^H da = -j*pi*cos(phi)*(M-1)/2 != 0``
    and makes the separate TX-/RX-derivative terms individually meaningless.

    Parameters
    ----------
    M   : int     -- Number of antenna elements.
    phi : float   -- Angle of arrival [rad], measured from array broadside.

    Returns
    -------
    a : ndarray, shape (M,), complex128
    """
    n = np.arange(M, dtype=np.float64) - (M - 1) / 2.0   # centered phase reference
    a = np.exp(1j * np.pi * n * np.sin(phi)) / np.sqrt(M)
    return a


def steering_vector_derivative(M: int, phi: float) -> np.ndarray:
    """
    Derivative of the ULA steering vector w.r.t. angle *phi*.

    .. math::
        \\dot{\\mathbf{a}}(\\phi) = \\frac{\\partial \\mathbf{a}}{\\partial \\phi}
        = j\\pi \\cos\\phi \\, \\mathrm{diag}(n) \\, \\mathbf{a}(\\phi), \\;\n        n = -(M-1)/2, \\ldots, (M-1)/2

    Parameters
    ----------
    M   : int     -- Number of antenna elements.
    phi : float   -- Angle of arrival [rad].

    Returns
    -------
    da : ndarray, shape (M,), complex128
    """
    n = np.arange(M, dtype=np.float64) - (M - 1) / 2.0   # centered phase reference
    a = steering_vector(M, phi)
    da = 1j * np.pi * np.cos(phi) * n * a
    return da


# =====================================================================
#  Communication channel generation
# =====================================================================

def generate_channels(config: ISACConfig,
                      user_positions: Optional[np.ndarray] = None,
                      rng: Optional[np.random.Generator] = None
                      ) -> Dict:
    """
    Generate downlink communication channels h_{b,k} for every BS-user pair.

    Each channel is NLOS Rayleigh fading with 3GPP UMa path loss:

    .. math::
        \\mathbf{h}_{b,k} = \\sqrt{\\mathrm{PL}_{b,k}^{\\mathrm{lin}}}
        \\; \\frac{\\mathcal{CN}(0, I_M)}{1}

    where PL_lin = 10^{-PL_dB/10} is the *linear* path-loss gain (< 1).

    Parameters
    ----------
    config         : ISACConfig
    user_positions : ndarray, shape (B, K_per_cell, 3) -- optional; generated if None.
    rng            : numpy random Generator

    Returns
    -------
    result : dict with keys
        ``'h'``            : dict  h[b][k] -> complex ndarray of shape (M,)
        ``'user_positions'``: ndarray (B, K_per_cell, 3)
        ``'path_loss_dB'`` : ndarray (B, B*K_per_cell)  -- PL from every BS to every user
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)

    if user_positions is None:
        user_positions = generate_user_positions(config, rng)

    B = config.B
    K = config.K_per_cell
    M = config.M

    # Flatten user positions for cross-cell path-loss computation
    # user_flat[b*K + k] = position of user k in cell b
    user_flat = user_positions.reshape(B * K, 3)

    # Path loss from every BS to every user (needed for interference computation)
    path_loss_dB = np.zeros((B, B * K))
    for b in range(B):
        for idx in range(B * K):
            d_3d = np.linalg.norm(config.bs_positions[b] - user_flat[idx])
            path_loss_dB[b, idx] = compute_path_loss(d_3d, config.fc_GHz,
                                                     model="3gpp_uma")

    # Generate small-scale fading channels h[b][k] for EVERY (BS, user) pair.
    # h[b][k]  is the channel from BS b to user (flat index k).
    # This is needed because user k in cell b' still receives interference from BS b.
    h: Dict[int, Dict[int, np.ndarray]] = {}
    for b in range(B):
        h[b] = {}
        for idx in range(B * K):
            pl_lin = 10.0 ** (-path_loss_dB[b, idx] / 10.0)
            fading = (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2.0)
            h[b][idx] = np.sqrt(pl_lin) * fading

    return {
        "h": h,
        "user_positions": user_positions,
        "path_loss_dB": path_loss_dB,
    }


# =====================================================================
#  Sensing channel generation
# =====================================================================

def _angle_from_bs_to_point(bs_pos: np.ndarray, point: np.ndarray,
                            boresight: float = 0.0) -> float:
    """
    AoA from a BS to a point, measured from that BS's array broadside.

    The global bearing is ``atan2(dy, dx)`` and ``boresight`` is the azimuth the
    array broadside points at, so the returned angle is wrapped to (-pi, pi].
    ``atan2`` is used rather than ``arctan`` so that all four quadrants are
    resolved.
    """
    dx = point[0] - bs_pos[0]
    dy = point[1] - bs_pos[1]
    return float(wrap_to_pi(np.arctan2(dy, dx) - boresight))


def _geometry_jacobian(bs_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """
    Jacobian G_{b,q} = d(phi_{b,q}) / d(p_q)  where p_q = [x_q, y_q].

    With phi = atan2(y_q - y_b, x_q - x_b) - psi_b and psi_b constant,

        d phi / d x_q = -(y_q - y_b) / r^2
        d phi / d y_q =  (x_q - x_b) / r^2

    where r^2 = (x_q - x_b)^2 + (y_q - y_b)^2.

    Returns
    -------
    G : ndarray, shape (1, 2)
        Row vector [d phi / d x_q,  d phi / d y_q].
    """
    dx = target_pos[0] - bs_pos[0]
    dy = target_pos[1] - bs_pos[1]
    r_sq = dx ** 2 + dy ** 2
    G = np.array([[-dy / r_sq, dx / r_sq]])
    return G


def generate_sensing_channels(config: ISACConfig,
                              target_positions: Optional[np.ndarray] = None,
                              rng: Optional[np.random.Generator] = None
                              ) -> Dict:
    """
    Generate sensing channel parameters for all BS-target pairs.

    For each (BS b, target q) pair:
      - AoA phi_{b,q}
      - distance d_{b,q}
      - complex amplitude beta_{b,q} (Rician LOS + Swerling-I RCS fluctuation)
      - steering vector a_{b,q}
      - steering vector derivative dot_a_{b,q}
      - geometry Jacobian G_{b,q}

    Rician model
    ------------
    beta_{b,q} = sqrt(PL_lin) * sqrt(sigma_rcs) *
                 ( sqrt(K/(K+1)) * e^{j*theta_los} + sqrt(1/(K+1)) * CN(0,1) )

    where PL is computed with LOS path loss, and K is the Rician K-factor.

    Parameters
    ----------
    config           : ISACConfig
    target_positions : ndarray, shape (Q, 3) -- optional; generated if None.
    rng              : numpy random Generator

    Returns
    -------
    result : dict with keys
        ``'phi'``             : ndarray (B, Q)             -- AoA angles [rad]
        ``'distance'``        : ndarray (B, Q)             -- 3-D distances [m]
        ``'beta'``            : ndarray (B, Q), complex    -- complex amplitudes
        ``'a'``               : dict a[b][q]  -> ndarray (M,) -- steering vectors
        ``'dot_a'``           : dict dot_a[b][q] -> ndarray (M,) -- derivatives
        ``'G'``               : dict G[b][q]  -> ndarray (1,2)  -- geometry Jacobians
        ``'D'``               : dict D[b][q]  -> ndarray (M,M)  -- rank-1 PSD dot_a dot_a^H
        ``'target_positions'``: ndarray (Q, 3)
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)

    if target_positions is None:
        target_positions = generate_target_positions(config, rng)

    B = config.B
    Q = config.Q
    M = config.M
    K_ric = config.rician_K_linear

    phi_arr = np.zeros((B, Q))
    dist_arr = np.zeros((B, Q))
    beta_arr = np.zeros((B, Q), dtype=np.complex128)
    a_dict: Dict[int, Dict[int, np.ndarray]] = {}
    dot_a_dict: Dict[int, Dict[int, np.ndarray]] = {}
    G_dict: Dict[int, Dict[int, np.ndarray]] = {}
    D_dict: Dict[int, Dict[int, np.ndarray]] = {}

    for b in range(B):
        a_dict[b] = {}
        dot_a_dict[b] = {}
        G_dict[b] = {}
        D_dict[b] = {}
        for q in range(Q):
            # Geometry
            d_3d = np.linalg.norm(config.bs_positions[b] - target_positions[q])
            phi = _angle_from_bs_to_point(config.bs_positions[b],
                                          target_positions[q],
                                          config.bs_boresight[b])

            phi_arr[b, q] = phi
            dist_arr[b, q] = d_3d

            # LOS path loss (linear gain)
            pl_dB = compute_path_loss(d_3d, config.fc_GHz, model="3gpp_uma_los")
            pl_lin = 10.0 ** (-pl_dB / 10.0)

            # Complex amplitude: Rician with Swerling-I RCS
            theta_los = rng.uniform(0, 2.0 * np.pi)
            los_component = np.sqrt(K_ric / (K_ric + 1.0)) * np.exp(1j * theta_los)
            nlos_component = (np.sqrt(1.0 / (K_ric + 1.0))
                              * (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0))
            beta_arr[b, q] = np.sqrt(pl_lin) * np.sqrt(config.sigma_rcs) * (los_component + nlos_component)

            # Steering vector and derivative
            a_bq = steering_vector(M, phi)
            dot_a_bq = steering_vector_derivative(M, phi)
            a_dict[b][q] = a_bq
            dot_a_dict[b][q] = dot_a_bq

            # Rank-1 PSD matrix D = dot_a dot_a^H
            D_dict[b][q] = np.outer(dot_a_bq, dot_a_bq.conj())

            # Geometry Jacobian
            G_dict[b][q] = _geometry_jacobian(config.bs_positions[b], target_positions[q])

    return {
        "phi": phi_arr,
        "distance": dist_arr,
        "beta": beta_arr,
        "a": a_dict,
        "dot_a": dot_a_dict,
        "G": G_dict,
        "D": D_dict,
        "target_positions": target_positions,
    }


# =====================================================================
#  Quick self-test
# =====================================================================

if __name__ == "__main__":
    from .config import make_config

    cfg = make_config(seed=42)
    rng = np.random.default_rng(cfg.seed)

    ch = generate_channels(cfg, rng=rng)
    sc = generate_sensing_channels(cfg, rng=rng)

    print("Communication channels h[b][k] shapes:")
    for b in ch["h"]:
        for k in ch["h"][b]:
            print(f"  h[{b}][{k}]: {ch['h'][b][k].shape}")

    print(f"\nSensing AoA (deg):\n{np.rad2deg(sc['phi'])}")
    print(f"Sensing distances (m):\n{sc['distance']}")
    print(f"|beta|:\n{np.abs(sc['beta'])}")

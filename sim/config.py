"""
config.py -- Simulation parameters for Multi-Cell ISAC Pareto-Optimal Beamforming.

System model:
  - B base stations, each with M-antenna ULA, serving K_per_cell single-antenna users.
  - Q radar targets sensed cooperatively (monostatic + bistatic).
  - Hexagonal cell layout with configurable ISD.
  - 3GPP UMa propagation at 28 GHz, 100 MHz bandwidth.
  - Proximal SCA-WMMSE algorithm parameters included.

All SI units unless otherwise noted. Angles in radians, powers in Watts (linear)
or dBm (where stated).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
#  Core dataclass
# ---------------------------------------------------------------------------

@dataclass
class ISACConfig:
    """Master configuration for the multi-cell ISAC simulation."""

    # ------ Network topology ------
    B: int = 2                          # Number of base stations
    M: int = 16                         # Antennas per BS (ULA), in {16, 32, 64}
    K_per_cell: int = 4                 # Users served per cell
    Q: int = 2                          # Number of radar targets, in {1, 2, 3}
    isd: float = 500.0                  # Inter-site distance [m]
    bs_height: float = 25.0             # BS antenna height [m]
    ue_height: float = 1.5              # UE antenna height [m]
    target_height: float = 1.5          # Target height [m]

    # ------ Carrier / bandwidth ------
    fc: float = 28e9                    # Carrier frequency [Hz]
    bandwidth: float = 100e6            # System bandwidth [Hz]

    # ------ Transmit power ------
    P_dBm: float = 40.0                # Per-BS transmit power [dBm]

    # ------ Propagation ------
    noise_figure_dB: float = 7.0        # Receiver noise figure [dB]
    rician_K_dB: float = 10.0           # Rician K-factor for LOS sensing [dB]
    sigma_rcs: float = 1.0              # Swerling-I RCS [m^2]

    # ------ Sensing prior (Assumption 1) ------
    # Prior position uncertainty per target, supplied by the outer tracking
    # loop.  J_prior = blkdiag_q (1 / prior_sigma_p^2) I_2, which is positive
    # definite, independent of w, and gives log det J the meaning of a
    # posterior information measure.  Set prior_sigma_p = np.inf for an
    # uninformative prior (Assumption 1 then fails and L_sen is unbounded).
    prior_sigma_p: float = 50.0         # [m]

    # ------ Algorithm ------
    rho: float = 0.1                    # Proximal parameter for SCA-WMMSE
    max_iter: int = 100                 # Maximum algorithm iterations
    tol: float = 1e-5                   # Convergence tolerance (relative change)

    # ------ Random seed ------
    seed: Optional[int] = None          # For reproducibility

    # ------ Derived (populated by __post_init__) ------
    fc_GHz: float = field(init=False)
    P_linear: float = field(init=False)         # Per-BS power [W]
    noise_power_dBm: float = field(init=False)  # Thermal noise [dBm]
    noise_power: float = field(init=False)       # Thermal noise [W]
    sigma_r_sq: float = field(init=False)        # Radar receiver noise variance [W]
    rician_K_linear: float = field(init=False)
    K_total: int = field(init=False)             # Total number of users
    bs_positions: np.ndarray = field(init=False, repr=False)
    bs_boresight: np.ndarray = field(init=False, repr=False)   # array broadside [rad]

    def __post_init__(self):
        self.fc_GHz = self.fc / 1e9

        # Transmit power in watts
        self.P_linear = 10.0 ** ((self.P_dBm - 30.0) / 10.0)

        # Noise power: -174 dBm/Hz + 10*log10(BW) + NF
        self.noise_power_dBm = -174.0 + 10.0 * np.log10(self.bandwidth) + self.noise_figure_dB
        self.noise_power = 10.0 ** ((self.noise_power_dBm - 30.0) / 10.0)

        # Radar noise variance (same thermal noise floor at each BS receiver)
        self.sigma_r_sq = self.noise_power

        # Rician K-factor linear
        self.rician_K_linear = 10.0 ** (self.rician_K_dB / 10.0)

        # Total users
        self.K_total = self.B * self.K_per_cell

        # BS positions on a hexagonal grid
        self.bs_positions = hexagonal_bs_positions(self.B, self.isd, self.bs_height)
        self.bs_boresight = bs_boresight_angles(self.bs_positions)


# ---------------------------------------------------------------------------
#  Hexagonal layout helpers
# ---------------------------------------------------------------------------

def build_j_prior(Q: int, prior_sigma_p: float) -> np.ndarray:
    """
    Prior Fisher information on the stacked target positions.

    The outer tracking loop (e.g. an EKF) supplies, for each target, a prior
    position covariance ``prior_sigma_p^2 I_2``.  Its inverse is the prior
    information, so

        J_prior = blkdiag_q ( 1 / prior_sigma_p^2 ) I_2   in R^{2Q x 2Q}.

    This is positive definite whenever ``prior_sigma_p`` is finite, which is
    exactly Assumption 1 of the manuscript.  It does not depend on the
    beamformers, so it shifts ``J(w)`` without changing its gradient.

    Parameters
    ----------
    Q             : number of targets
    prior_sigma_p : prior position standard deviation per target [m];
                    ``np.inf`` gives a zero (uninformative) prior.

    Returns
    -------
    J_prior : ndarray, shape (2Q, 2Q)
    """
    if not np.isfinite(prior_sigma_p):
        return np.zeros((2 * Q, 2 * Q))
    if prior_sigma_p <= 0:
        raise ValueError("prior_sigma_p must be positive")
    return np.eye(2 * Q) / float(prior_sigma_p) ** 2


def bs_boresight_angles(bs_positions: np.ndarray) -> np.ndarray:
    """
    Array broadside direction for each BS, in the global frame.

    Each ULA is oriented so that its broadside points at the network centroid,
    which is the region the BSs jointly cover.  Targets in the coverage area
    then sit near broadside, where the angular sensitivity |cos(phi)| of a ULA
    is largest, rather than near endfire.

    With the boresight fixed, the AoA measured from broadside is

        phi_{b,q} = wrap( atan2(y_q - y_b, x_q - x_b) - psi_b )

    and because psi_b is a constant, the geometry Jacobian is unchanged:

        d phi_{b,q} / d p_q = [-(y_q - y_b), (x_q - x_b)] / r^2.

    Returns
    -------
    psi : ndarray, shape (B,)   -- broadside azimuth per BS [rad]
    """
    xy = bs_positions[:, :2]
    centroid = xy.mean(axis=0)
    d = centroid - xy
    psi = np.arctan2(d[:, 1], d[:, 0])
    # A single BS at the centroid has no preferred direction; use +x.
    psi[np.linalg.norm(d, axis=1) < 1e-9] = 0.0
    return psi


def wrap_to_pi(x):
    """Wrap an angle (or array of angles) to (-pi, pi]."""
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


def hexagonal_bs_positions(B: int, isd: float, bs_height: float) -> np.ndarray:
    """
    Place B base stations on a hexagonal lattice centred at the origin.

    For B = 1 : single BS at origin.
    For B = 2 : two BSs separated by ISD along x-axis, symmetric about origin.
    For B = 3 : equilateral triangle centred at origin.
    For B = 7 : canonical 7-cell hexagonal layout (centre + 6 neighbours).

    Returns
    -------
    positions : ndarray, shape (B, 3)
        3-D positions [x, y, z] in metres.
    """
    if B == 1:
        coords = np.array([[0.0, 0.0]])
    elif B == 2:
        coords = np.array([
            [-isd / 2.0, 0.0],
            [ isd / 2.0, 0.0],
        ])
    elif B == 3:
        # Equilateral triangle centred at origin
        angles = np.array([np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi / 3.0,
                           np.pi / 2.0 + 4.0 * np.pi / 3.0])
        r = isd / np.sqrt(3.0)
        coords = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    elif B == 7:
        # Centre cell plus 6 surrounding cells
        coords = [np.array([0.0, 0.0])]
        for i in range(6):
            angle = np.pi / 3.0 * i
            coords.append(np.array([isd * np.cos(angle), isd * np.sin(angle)]))
        coords = np.array(coords)
    else:
        # Generic: place on a ring of radius isd around origin
        angles = np.linspace(0, 2.0 * np.pi, B, endpoint=False)
        coords = np.column_stack([isd * np.cos(angles), isd * np.sin(angles)])

    positions = np.zeros((B, 3))
    positions[:, :2] = coords
    positions[:, 2] = bs_height
    return positions


# ---------------------------------------------------------------------------
#  Random geometry generators
# ---------------------------------------------------------------------------

def generate_user_positions(config: ISACConfig,
                            rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Drop K_per_cell users uniformly in each cell (disk of radius ISD/2 around BS).

    Parameters
    ----------
    config : ISACConfig
    rng    : numpy random Generator (created from config.seed if None)

    Returns
    -------
    user_pos : ndarray, shape (B, K_per_cell, 3)
        3-D positions of every user.
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)

    cell_radius = config.isd / 2.0
    min_dist = 10.0  # minimum BS-UE distance [m]

    user_pos = np.zeros((config.B, config.K_per_cell, 3))
    for b in range(config.B):
        count = 0
        while count < config.K_per_cell:
            # Uniform in a disk via rejection sampling
            xy = rng.uniform(-cell_radius, cell_radius, size=(2,))
            if np.linalg.norm(xy) < min_dist or np.linalg.norm(xy) > cell_radius:
                continue
            user_pos[b, count, 0] = config.bs_positions[b, 0] + xy[0]
            user_pos[b, count, 1] = config.bs_positions[b, 1] + xy[1]
            user_pos[b, count, 2] = config.ue_height
            count += 1

    return user_pos


def generate_target_positions(config: ISACConfig,
                              rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Place Q targets uniformly in the region covered by all cells.

    Targets are dropped in a circle of radius ISD centred at the network centroid
    so that they are visible to multiple BSs (enabling bistatic sensing).

    Parameters
    ----------
    config : ISACConfig
    rng    : numpy random Generator (created from config.seed if None)

    Returns
    -------
    target_pos : ndarray, shape (Q, 3)
        3-D positions of each target.
    """
    if rng is None:
        rng = np.random.default_rng(config.seed)

    centroid = config.bs_positions[:, :2].mean(axis=0)
    outer_radius = config.isd  # targets can be up to ISD from centroid
    min_dist_from_bs = 20.0    # avoid targets on top of a BS

    target_pos = np.zeros((config.Q, 3))
    count = 0
    while count < config.Q:
        xy = centroid + rng.uniform(-outer_radius, outer_radius, size=(2,))
        if np.linalg.norm(xy - centroid) > outer_radius:
            continue
        # Ensure some minimum distance from every BS
        dists = np.linalg.norm(config.bs_positions[:, :2] - xy, axis=1)
        if np.any(dists < min_dist_from_bs):
            continue
        target_pos[count, 0] = xy[0]
        target_pos[count, 1] = xy[1]
        target_pos[count, 2] = config.target_height
        count += 1

    return target_pos


# ---------------------------------------------------------------------------
#  Convenience factory
# ---------------------------------------------------------------------------

def make_config(**overrides) -> ISACConfig:
    """
    Create an ISACConfig with optional keyword overrides.

    Example
    -------
    >>> cfg = make_config(B=3, M=32, Q=3, seed=42)
    """
    return ISACConfig(**overrides)


# ---------------------------------------------------------------------------
#  Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = make_config(seed=0)
    print(cfg)
    print(f"\nBS positions (m):\n{cfg.bs_positions}")
    rng = np.random.default_rng(cfg.seed)
    u = generate_user_positions(cfg, rng)
    t = generate_target_positions(cfg, rng)
    print(f"\nUser positions shape: {u.shape}")
    print(f"Target positions shape: {t.shape}")
    print(f"\nNoise power: {cfg.noise_power_dBm:.1f} dBm = {cfg.noise_power:.2e} W")
    print(f"TX power   : {cfg.P_dBm} dBm = {cfg.P_linear:.2f} W")

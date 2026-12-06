"""
fim.py -- Fisher Information Matrix computation for multi-cell ISAC sensing.

Computes the FIM for angle-of-arrival (AoA) based target localisation using
monostatic and bistatic measurements from B cooperating base stations.

Target state: p_q = [x_q, y_q]  for each target q = 1, ..., Q.
The aggregate parameter vector is theta = [p_1^T, ..., p_Q^T]^T  of size 2Q.

FIM contributions
-----------------
Monostatic (BS b senses target q via its own transmission):
    J_{b,q}^{mono} = (2 |beta_{b,q}|^2 / sigma_r^2)
                     * Re{ sum_k w_{b,k}^H D_{b,q} w_{b,k} }
                     * G_{b,q}^T G_{b,q}

Bistatic (BS b1 transmits, BS b2 receives, sensing target q):
    Similar structure with cross-cell steering vectors and geometry.

Aggregate FIM:
    J(w) = J_prior + sum_{b} J_b^{mono}(w) + sum_{b1 != b2} J_{b1,b2}^{bi}(w)
"""

from typing import Dict, Optional, Tuple

import numpy as np

from .config import ISACConfig, build_j_prior


def _beta_link(beta, b1, b2, q):
    """Echo coefficient of the link (transmitter b1, receiver b2) for target q.

    ``beta`` is either (B, B, Q), indexed [tx, rx, target], or the older (B, Q)
    form in which every link from b1 carries the illuminating BS's coefficient.
    """
    beta = np.asarray(beta)
    if beta.ndim == 3:
        return beta[b1, b2, q]
    return beta[b1, q]


# =====================================================================
#  Monostatic FIM
# =====================================================================

def compute_monostatic_fim(w: Dict[int, Dict[int, np.ndarray]],
                           config: ISACConfig,
                           sensing_channels: Dict
                           ) -> np.ndarray:
    """
    Monostatic AoA FIM for all BS-target pairs.

    For each BS b and target q:

    .. math::
        J_{b,q}^{\\mathrm{mono}} =
        \\frac{2 |\\beta_{b,q}|^2}{\\sigma_r^2}
        \\left( \\sum_k \\Re\\{\\mathbf{w}_{b,k}^H \\mathbf{D}_{b,q} \\mathbf{w}_{b,k}\\} \\right)
        \\mathbf{G}_{b,q}^T \\mathbf{G}_{b,q}

    where D_{b,q} = dot_a_{b,q} dot_a_{b,q}^H.

    The individual 2x2 blocks are assembled into the aggregate 2Q x 2Q FIM
    (block-diagonal contribution since monostatic terms couple only to the
    same target's position parameters).

    Parameters
    ----------
    w                : dict  w[b][k] -> ndarray (M,)
    config           : ISACConfig
    sensing_channels : dict from generate_sensing_channels()

    Returns
    -------
    J_mono : ndarray, shape (2*Q, 2*Q)
    """
    B = config.B
    Q = config.Q
    K = config.K_per_cell
    sigma_r_sq = config.sigma_r_sq

    beta = sensing_channels["beta"]       # (B, Q)
    D = sensing_channels["D"]             # D[b][q] -> (M, M)
    G = sensing_channels["G"]             # G[b][q] -> (1, 2)
    a = sensing_channels["a"]             # a[b][q] -> (M,)
    dot_a = sensing_channels["dot_a"]     # dot_a[b][q] -> (M,)

    J_mono = np.zeros((2 * Q, 2 * Q))

    for b in range(B):
        for q in range(Q):
            # Exact monostatic angular information (centered array, so the
            # TX/RX cross term a^H da vanishes identically):
            #   sum_k [ w^H D w  +  ||da||^2 |a^H w|^2 ]
            # The second ("RX-derivative") term is NOT negligible; for a beam
            # matched to the target it is the only surviving term.
            rx_info = np.real(dot_a[b][q].conj() @ dot_a[b][q])   # ||da_{b,q}||^2
            bf_scalar = 0.0
            for k in range(K):
                # User flat index for cell b, user k
                w_bk = w[b][k]
                val = w_bk.conj() @ D[b][q] @ w_bk                     # TX-derivative
                val = val + rx_info * np.abs(a[b][q].conj() @ w_bk) ** 2   # RX-derivative
                bf_scalar += np.real(val)

            # Scaling coefficient
            coeff = (2.0 * np.abs(_beta_link(beta, b, b, q)) ** 2 / sigma_r_sq) * bf_scalar

            # Geometry contribution: G^T G  (2x2)
            G_bq = G[b][q]                    # (1, 2)
            GtG = G_bq.T @ G_bq               # (2, 2)

            # Place in the aggregate FIM (block for target q)
            idx = 2 * q
            J_mono[idx:idx + 2, idx:idx + 2] += coeff * GtG

    return J_mono


# =====================================================================
#  Bistatic FIM
# =====================================================================

def compute_bistatic_fim(w: Dict[int, Dict[int, np.ndarray]],
                         config: ISACConfig,
                         sensing_channels: Dict
                         ) -> np.ndarray:
    """
    Bistatic AoA FIM summed over all transmitter-receiver BS pairs.

    For each pair (b1, b2) with b1 != b2 and target q, the bistatic FIM
    contribution at the receiver b2 depends on the transmit beamformers
    at b1 and the receive AoA at b2:

    .. math::
        J_{b1,b2,q}^{\\mathrm{bi}} =
        \\frac{2 |\\beta_{b1,q}|^2 |\\beta_{b2,q}|^2}{\\sigma_r^2 |\\beta_{b2,q}|^2}
        \\left( \\sum_k \\Re\\{\\mathbf{w}_{b1,k}^H
            \\mathbf{a}_{b1,q} \\mathbf{a}_{b1,q}^H \\mathbf{w}_{b1,k}\\} \\right)
        \\cdot \\text{(receive AoA information at } b2 \\text{)}

    Simplified model: the receive AoA information at b2 is governed by
    dot_a_{b2,q}^H dot_a_{b2,q} (the effective receive aperture), yielding:

    .. math::
        J_{b1,b2,q}^{\\mathrm{bi}} =
        \\frac{2 |\\beta_{b1,q}|^2}{\\sigma_r^2}
        \\left( \\sum_k |\\mathbf{a}_{b1,q}^H \\mathbf{w}_{b1,k}|^2 \\right)
        \\| \\dot{\\mathbf{a}}_{b2,q} \\|^2
        \\; \\mathbf{G}_{b2,q}^T \\mathbf{G}_{b2,q}

    Parameters
    ----------
    w                : dict  w[b][k] -> ndarray (M,)
    config           : ISACConfig
    sensing_channels : dict

    Returns
    -------
    J_bi : ndarray, shape (2*Q, 2*Q)
    """
    B = config.B
    Q = config.Q
    K = config.K_per_cell
    sigma_r_sq = config.sigma_r_sq

    beta = sensing_channels["beta"]
    a = sensing_channels["a"]             # a[b][q] -> (M,)
    dot_a = sensing_channels["dot_a"]     # dot_a[b][q] -> (M,)
    D = sensing_channels["D"]             # D[b][q] -> (M, M)
    G = sensing_channels["G"]             # G[b][q] -> (1, 2)

    J_bi = np.zeros((2 * Q, 2 * Q))

    for b1 in range(B):
        for b2 in range(B):
            if b1 == b2:
                continue  # skip monostatic
            for q in range(Q):
                # Target position perturbs BOTH the departure angle at b1 and
                # the arrival angle at b2, so the FIM carries two blocks with
                # DIFFERENT geometry Jacobians.  (The b1/b2 cross block vanishes
                # only because the arrays are phase-centered, a^H da = 0.)
                tx_gain = 0.0     # sum_k |a_{b1,q}^H w_{b1,k}|^2  (RX-angle sensitivity)
                tx_deriv = 0.0    # sum_k w^H D_{b1,q} w           (TX-angle sensitivity)
                for k in range(K):
                    w_bk = w[b1][k]
                    tx_gain += np.abs(a[b1][q].conj() @ w_bk) ** 2
                    tx_deriv += np.real(w_bk.conj() @ D[b1][q] @ w_bk)

                # Receive angular information at BS b2
                rx_info = np.real(dot_a[b2][q].conj() @ dot_a[b2][q])

                c0 = 2.0 * np.abs(_beta_link(beta, b1, b2, q)) ** 2 / sigma_r_sq

                G_b2q = G[b2][q]
                GtG_rx = G_b2q.T @ G_b2q      # receive-side geometry
                G_b1q = G[b1][q]
                GtG_tx = G_b1q.T @ G_b1q      # transmit-side geometry

                idx = 2 * q
                J_bi[idx:idx + 2, idx:idx + 2] += (
                    c0 * tx_gain * rx_info * GtG_rx + c0 * tx_deriv * GtG_tx)

    return J_bi


# =====================================================================
#  Bilinear-form term list (shared by the SDR benchmark)
# =====================================================================

def fim_bilinear_terms(config, sensing_channels):
    """
    Enumerate the aggregate FIM as a list of bilinear terms.

    Each term contributes

        c * ( sum_k w_{b,k}^H Psi w_{b,k} ) * GtG   into block `q`

    so that

        J(w) = J_prior + sum_terms  c * tr(Psi R_{x,b}) * E_{b_blk,q}.

    This is the representation used in the manuscript (eq. 13).  Keeping a
    single source of truth here prevents the SDR benchmark from drifting away
    from ``compute_aggregate_fim``.

    Returns
    -------
    terms : list of dict with keys
        ``b``   : index of the TRANSMITTING BS whose beamformers enter
        ``q``   : target index (selects the 2x2 diagonal block)
        ``c``   : real non-negative scalar coefficient
        ``Psi`` : (M, M) Hermitian PSD matrix
        ``GtG`` : (2, 2) geometry matrix for the block
    """
    B, Q = config.B, config.Q
    sigma_r_sq = config.sigma_r_sq
    beta = sensing_channels["beta"]
    a = sensing_channels["a"]
    dot_a = sensing_channels["dot_a"]
    D = sensing_channels["D"]
    G = sensing_channels["G"]

    terms = []
    for q in range(Q):
        for b1 in range(B):
            A_b1 = np.outer(a[b1][q], a[b1][q].conj())
            GtG_tx = G[b1][q].T @ G[b1][q]
            for b2 in range(B):
                c0 = 2.0 * np.abs(_beta_link(beta, b1, b2, q)) ** 2 / sigma_r_sq
                rx_info = float(np.real(dot_a[b2][q].conj() @ dot_a[b2][q]))
                GtG_rx = G[b2][q].T @ G[b2][q]
                if b1 == b2:
                    # monostatic: both derivative terms share the same geometry
                    terms.append(dict(b=b1, q=q, c=c0,
                                      Psi=D[b1][q] + rx_info * A_b1,
                                      GtG=GtG_tx))
                else:
                    # receive-angle sensitivity, receive-side geometry
                    terms.append(dict(b=b1, q=q, c=c0 * rx_info,
                                      Psi=A_b1, GtG=GtG_rx))
                    # transmit-angle sensitivity, transmit-side geometry
                    terms.append(dict(b=b1, q=q, c=c0,
                                      Psi=D[b1][q], GtG=GtG_tx))
    return terms


def sensing_lipschitz_bound(config, sensing_channels, J_prior=None):
    """
    Rigorous upper bound on the Lipschitz constant L_sen of grad U_sen on W.

    Write the aggregate FIM in bilinear form (eq. 13 of the manuscript),

        J(w) = J_0 + sum_i c_i q_i(w) E_i,   q_i(w) = sum_k w_{b_i,k}^H Psi_i w_{b_i,k},

    with c_i >= 0, Psi_i >= 0, E_i >= 0 and J_0 = J_prior > 0 (Assumption 1).
    For U(w) = log det J(w) the second directional derivative along a unit
    direction d is

        U''(d) = sum_i c_i q_i''(d) tr(J^-1 E_i)  -  tr(J^-1 Jd J^-1 Jd),

    where Jd = sum_i c_i q_i'(d) E_i and q_i''(d) = 2 sum_k d_k^H Psi_i d_k.
    The first term is non-negative and the second is non-positive, so bounding
    each in magnitude and adding gives a valid bound on |U''(d)|, hence on the
    spectral norm of the Hessian, hence on L_sen:

      T1 = 2 sum_i c_i lmax(Psi_i) tr(J_0^-1 E_i)                    (uses J^-1 <= J_0^-1)
      T2 = 4 P_max ( sum_i c_i lmax(Psi_i) ||E_i||_F )^2 / lmin(J_0)^2
      L_sen <= T1 + T2

    using ||w_b||^2 <= P_b on the feasible set.  Every quantity is computable
    from the channel realization, so this certifies the hypothesis
    rho >= (1 - eta) L_sen of Theorem 2 rather than assuming it.

    Returns
    -------
    L_bound : float
    parts   : dict with the two contributions, for reporting
    """
    Q = config.Q
    if J_prior is None:
        J_prior = build_j_prior(Q, config.prior_sigma_p)
    ev = np.linalg.eigvalsh(J_prior)
    if ev.min() <= 0:
        return np.inf, {"T1": np.inf, "T2": np.inf}
    J0_inv = np.linalg.inv(J_prior)
    P_max = float(config.P_linear)

    terms = fim_bilinear_terms(config, sensing_channels)
    T1 = 0.0
    S = 0.0
    for t in terms:
        lmax_psi = float(np.linalg.eigvalsh(t["Psi"])[-1])
        E = np.zeros((2 * Q, 2 * Q))
        i0 = 2 * t["q"]
        E[i0:i0 + 2, i0:i0 + 2] = t["GtG"]
        T1 += 2.0 * t["c"] * lmax_psi * float(np.real(np.trace(J0_inv @ E)))
        S += t["c"] * lmax_psi * float(np.linalg.norm(E, "fro"))
    T2 = 4.0 * P_max * S ** 2 / ev.min() ** 2
    return T1 + T2, {"T1": T1, "T2": T2}


# =====================================================================
#  Aggregate FIM
# =====================================================================

def compute_aggregate_fim(w: Dict[int, Dict[int, np.ndarray]],
                          config: ISACConfig,
                          sensing_channels: Dict,
                          J_prior: Optional[np.ndarray] = None
                          ) -> np.ndarray:
    """
    Total FIM combining prior, monostatic, and bistatic contributions.

    .. math::
        \\mathbf{J}(\\mathbf{w}) = \\mathbf{J}_{\\mathrm{prior}}
        + \\mathbf{J}^{\\mathrm{mono}}(\\mathbf{w})
        + \\mathbf{J}^{\\mathrm{bi}}(\\mathbf{w})

    Parameters
    ----------
    w                : dict  w[b][k]
    config           : ISACConfig
    sensing_channels : dict
    J_prior          : ndarray (2Q, 2Q) or None (defaults to small diagonal)

    Returns
    -------
    J : ndarray, shape (2*Q, 2*Q)
    """
    Q = config.Q
    dim = 2 * Q

    if J_prior is None:
        # Assumption 1: positive-definite prior from the outer tracking loop.
        J_prior = build_j_prior(Q, config.prior_sigma_p)

    J_mono = compute_monostatic_fim(w, config, sensing_channels)
    J_bi = compute_bistatic_fim(w, config, sensing_channels)

    J = J_prior + J_mono + J_bi
    return J


# =====================================================================
#  Sensing utility and CRB
# =====================================================================

def compute_sensing_utility(J: np.ndarray) -> float:
    """
    Sensing utility: log det(J).

    Uses slogdet for numerical stability.

    Parameters
    ----------
    J : ndarray, shape (2Q, 2Q) -- aggregate FIM (must be positive definite)

    Returns
    -------
    utility : float   --  log det(J)
    """
    sign, logdet = np.linalg.slogdet(J)
    if sign <= 0:
        return -np.inf
    return logdet


def compute_crb(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cramer-Rao Bound from the aggregate FIM.

    Parameters
    ----------
    J : ndarray, shape (2Q, 2Q)

    Returns
    -------
    J_inv   : ndarray, shape (2Q, 2Q) -- inverse FIM (CRB matrix)
    rmse_q  : ndarray, shape (Q,)     -- per-target position RMSE [m]
              RMSE_q = sqrt( tr( [J^{-1}]_{2q:2q+2, 2q:2q+2} ) )
    """
    J_inv = np.linalg.inv(J)
    Q = J.shape[0] // 2
    rmse_q = np.zeros(Q)
    for q in range(Q):
        idx = 2 * q
        block = J_inv[idx:idx + 2, idx:idx + 2]
        rmse_q[q] = np.sqrt(np.real(np.trace(block)))
    return J_inv, rmse_q


# =====================================================================
#  Sensing gradient w.r.t. beamformers
# =====================================================================

def compute_sensing_gradient(w: Dict[int, Dict[int, np.ndarray]],
                             config: ISACConfig,
                             sensing_channels: Dict,
                             J_inv: np.ndarray
                             ) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Gradient of log det J(w) with respect to each beamformer w_{b,k}.

    For the monostatic contribution:

    .. math::
        \\nabla_{\\mathbf{w}_{b,k}} \\log\\det \\mathbf{J}
        = \\sum_q c_{b,q}^{\\mathrm{mono}}
          \\, \\mathrm{tr}\\!\\left(\\mathbf{J}^{-1} \\mathbf{E}_q\\right)
          \\, \\mathbf{D}_{b,q} \\, \\mathbf{w}_{b,k}

    where E_q is the 2x2-block elementary matrix for target q placed in the
    2Q x 2Q structure, and

    .. math::
        c_{b,q}^{\\mathrm{mono}} = \\frac{2 |\\beta_{b,q}|^2}{\\sigma_r^2}

    For the bistatic contribution (BS b as transmitter):

    .. math::
        \\nabla_{\\mathbf{w}_{b,k}} \\log\\det \\mathbf{J}^{\\mathrm{bi}}
        = \\sum_{b' \\ne b} \\sum_q c_{b,q}^{\\mathrm{bi,}b'}
          \\, \\mathrm{tr}\\!\\left(\\mathbf{J}^{-1} \\mathbf{E}_q^{b'}\\right)
          \\, \\mathbf{a}_{b,q} \\mathbf{a}_{b,q}^H \\, \\mathbf{w}_{b,k}

    Parameters
    ----------
    w                : dict  w[b][k] -> ndarray (M,)
    config           : ISACConfig
    sensing_channels : dict
    J_inv            : ndarray (2Q, 2Q) -- precomputed inverse FIM

    Returns
    -------
    grad : dict  grad[b][k] -> ndarray (M,), complex
        Gradient of log det J w.r.t. w_{b,k}^*.
    """
    B = config.B
    Q = config.Q
    K = config.K_per_cell
    M = config.M
    sigma_r_sq = config.sigma_r_sq

    beta = sensing_channels["beta"]
    D = sensing_channels["D"]             # D[b][q] -> (M, M)
    G = sensing_channels["G"]             # G[b][q] -> (1, 2)
    a = sensing_channels["a"]             # a[b][q] -> (M,)
    dot_a = sensing_channels["dot_a"]     # dot_a[b][q] -> (M,)

    # Precompute tr(J_inv @ E_q @ GtG) for each (b, q) combination.
    # For monostatic: E_q contribution weighted by G_{b,q}^T G_{b,q}.
    # tr(J_inv * block_q) where block_q has GtG at position (2q, 2q).

    grad: Dict[int, Dict[int, np.ndarray]] = {}

    for b in range(B):
        grad[b] = {}
        for k in range(K):
            g_bk = np.zeros(M, dtype=np.complex128)

            # --- Monostatic gradient ---
            for q in range(Q):
                idx = 2 * q
                G_bq = G[b][q]          # (1, 2)
                GtG = G_bq.T @ G_bq     # (2, 2)

                # tr(J_inv_block_q @ GtG)
                J_inv_block = J_inv[idx:idx + 2, idx:idx + 2]
                trace_term = np.real(np.trace(J_inv_block @ GtG))

                coeff_mono = 2.0 * np.abs(_beta_link(beta, b, b, q)) ** 2 / sigma_r_sq

                # d/dw* of [ w^H D w + ||da||^2 |a^H w|^2 ]
                rx_info = np.real(dot_a[b][q].conj() @ dot_a[b][q])
                a_bq = a[b][q]
                psi_w = (D[b][q] @ w[b][k]
                         + rx_info * a_bq * (a_bq.conj() @ w[b][k]))
                g_bk += coeff_mono * trace_term * psi_w

            # --- Bistatic gradient (BS b as transmitter) ---
            for b2 in range(B):
                if b2 == b:
                    continue
                for q in range(Q):
                    idx = 2 * q
                    J_inv_block = J_inv[idx:idx + 2, idx:idx + 2]

                    # receive-side geometry block (b2) multiplies the a a^H term
                    G_b2q = G[b2][q]
                    trace_rx = np.real(np.trace(J_inv_block @ (G_b2q.T @ G_b2q)))
                    # transmit-side geometry block (b) multiplies the D term
                    G_bq = G[b][q]
                    trace_tx = np.real(np.trace(J_inv_block @ (G_bq.T @ G_bq)))

                    rx_info = np.real(dot_a[b2][q].conj() @ dot_a[b2][q])
                    c0 = 2.0 * np.abs(_beta_link(beta, b, b2, q)) ** 2 / sigma_r_sq

                    a_bq = a[b][q]
                    proj = a_bq * (a_bq.conj() @ w[b][k])

                    g_bk += c0 * (rx_info * trace_rx * proj
                                  + trace_tx * (D[b][q] @ w[b][k]))

            grad[b][k] = g_bk

    return grad


# =====================================================================
#  Quick self-test
# =====================================================================

if __name__ == "__main__":
    from .config import make_config
    from .channel import generate_sensing_channels

    cfg = make_config(seed=42, B=2, Q=2)
    rng = np.random.default_rng(cfg.seed)
    sc = generate_sensing_channels(cfg, rng=rng)

    # Random beamformers (normalised to satisfy power constraint)
    w: Dict[int, Dict[int, np.ndarray]] = {}
    for b in range(cfg.B):
        w[b] = {}
        for k in range(cfg.K_per_cell):
            v = (rng.standard_normal(cfg.M) + 1j * rng.standard_normal(cfg.M)) / np.sqrt(2)
            w[b][k] = v * np.sqrt(cfg.P_linear / cfg.K_per_cell) / np.linalg.norm(v)

    J = compute_aggregate_fim(w, cfg, sc)
    print(f"Aggregate FIM (shape {J.shape}):")
    print(J)

    utility = compute_sensing_utility(J)
    print(f"\nSensing utility (log det J) = {utility:.4f}")

    J_inv, rmse = compute_crb(J)
    print(f"Per-target RMSE (m): {rmse}")

    grad = compute_sensing_gradient(w, cfg, sc, J_inv)
    for b in grad:
        for k in grad[b]:
            print(f"||grad[{b}][{k}]|| = {np.linalg.norm(grad[b][k]):.6e}")

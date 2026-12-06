"""
validate_fim.py -- Numerical validation of the monostatic/bistatic FIM model.

This script certifies the closed-form Fisher information expressions used by
``fim.py`` and ``run_gpu.py`` against a *ground-truth* FIM obtained by numerical
differentiation of the measurement mean with respect to the target positions.

Ground-truth model
------------------
For transmitter BS b1 and receiver BS b2 (b1 == b2 gives the monostatic case),
the matched-filtered mean over a symbol block is

    mu_{b1,b2,q}(p_q) = beta_{b1,b2,q} * a_{b2}(phi_{b2}(p_q)) * a_{b1}^H(phi_{b1}(p_q)) * W_{b1}

with W_{b1} = [w_{b1,1}, ..., w_{b1,K}] the transmit beamformer matrix.  For a
Gaussian observation with known covariance sigma_r^2 I, the FIM block for
target q is

    [J_q]_{ij} = (2 / sigma_r^2) * Re{ tr( (d mu / d p_i)^H (d mu / d p_j) ) }

and independent (b1, b2) links add.  This is differentiated by central finite
differences, so it makes NO structural assumption about which derivative terms
survive.

Three model variants are compared against it:

  exact        : the ground truth above
  corrected    : the current fim.py (TX-derivative + RX-derivative, both blocks)
  legacy       : the expressions of an earlier iteration of this code
                 (monostatic TX-derivative only; bistatic RX-angle only)

The script additionally reports:
  * the array cross term |a^H da|, which must be 0 for a centered array;
  * the nuisance-parameter (unknown complex beta) equivalent FIM via Schur
    complement, quantifying the gap to the known-beta model;
  * a finite-difference check of ``compute_sensing_gradient``.

Run with:  python -m sim.validate_fim
"""

import numpy as np

from .config import ISACConfig, build_j_prior
from .channel import (generate_sensing_channels, steering_vector,
                      steering_vector_derivative)
from .fim import compute_aggregate_fim, compute_sensing_gradient, _beta_link


# =====================================================================
#  Ground-truth FIM by numerical differentiation
# =====================================================================

def _angle(bs_xy, p_xy, psi=0.0):
    """AoA from the array broadside, matching channel._angle_from_bs_to_point:
    phi = wrap( atan2(dy, dx) - psi_b )."""
    th = np.arctan2(p_xy[1] - bs_xy[1], p_xy[0] - bs_xy[0])
    return (th - psi + np.pi) % (2 * np.pi) - np.pi


def _mean_matrix(p_xy, b1, b2, beta_b1q, W_b1, bs_xy, M, psi):
    """Matched-filtered mean mu for link (b1 -> b2) at target position p_xy."""
    a_tx = steering_vector(M, _angle(bs_xy[b1], p_xy, psi[b1]))
    a_rx = steering_vector(M, _angle(bs_xy[b2], p_xy, psi[b2]))
    return beta_b1q * np.outer(a_rx, a_tx.conj() @ W_b1)


def exact_fim(w, config, sc, h=1e-4):
    """Ground-truth 2Q x 2Q FIM by central differences on the measurement mean."""
    B, Q, K, M = config.B, config.Q, config.K_per_cell, config.M
    bs_xy = config.bs_positions[:, :2]
    psi = config.bs_boresight
    tgt = sc["target_positions"][:, :2]
    beta = sc["beta"]
    sigma_r_sq = config.sigma_r_sq

    W = {b: np.column_stack([w[b][k] for k in range(K)]) for b in range(B)}
    J = np.zeros((2 * Q, 2 * Q))

    for q in range(Q):
        p0 = tgt[q]
        for b1 in range(B):
            for b2 in range(B):
                d = []
                for i in range(2):
                    e = np.zeros(2)
                    e[i] = h
                    mp = _mean_matrix(p0 + e, b1, b2, _beta_link(beta, b1, b2, q), W[b1], bs_xy, M, psi)
                    mm = _mean_matrix(p0 - e, b1, b2, _beta_link(beta, b1, b2, q), W[b1], bs_xy, M, psi)
                    d.append((mp - mm) / (2 * h))
                blk = np.zeros((2, 2))
                for i in range(2):
                    for j in range(2):
                        blk[i, j] = (2.0 / sigma_r_sq) * np.real(
                            np.trace(d[i].conj().T @ d[j]))
                J[2 * q:2 * q + 2, 2 * q:2 * q + 2] += blk
    return J


def equivalent_fim_unknown_beta(w, config, sc, h=1e-4):
    """
    Ground-truth FIM for the target positions when the complex path
    coefficients beta are unknown nuisance parameters, obtained by building the
    joint FIM over (positions, Re beta, Im beta) and taking the Schur complement.
    """
    B, Q, K, M = config.B, config.Q, config.K_per_cell, config.M
    bs_xy = config.bs_positions[:, :2]
    psi = config.bs_boresight
    tgt = sc["target_positions"][:, :2]
    beta = sc["beta"]
    sigma_r_sq = config.sigma_r_sq
    W = {b: np.column_stack([w[b][k] for k in range(K)]) for b in range(B)}

    J_pos = np.zeros((2 * Q, 2 * Q))
    for q in range(Q):
        p0 = tgt[q]
        # Per target: parameters are (x, y) plus (Re, Im) of each link's beta.
        links = [(b1, b2) for b1 in range(B) for b2 in range(B)]
        n_nu = 2 * len(links)
        Jf = np.zeros((2 + n_nu, 2 + n_nu))
        derivs = {}
        for li, (b1, b2) in enumerate(links):
            dp = []
            for i in range(2):
                e = np.zeros(2)
                e[i] = h
                mp = _mean_matrix(p0 + e, b1, b2, _beta_link(beta, b1, b2, q), W[b1], bs_xy, M, psi)
                mm = _mean_matrix(p0 - e, b1, b2, _beta_link(beta, b1, b2, q), W[b1], bs_xy, M, psi)
                dp.append((mp - mm) / (2 * h))
            dbR = _mean_matrix(p0, b1, b2, 1.0, W[b1], bs_xy, M, psi)
            dbI = _mean_matrix(p0, b1, b2, 1j, W[b1], bs_xy, M, psi)
            derivs[li] = dp + [dbR, dbI]

        def idx_of(li, t):
            # t = 0,1 -> position ; t = 2,3 -> that link's beta components
            return t if t < 2 else 2 + 2 * li + (t - 2)

        for li in range(len(links)):
            dl = derivs[li]
            for t1 in range(4):
                for t2 in range(4):
                    i1, i2 = idx_of(li, t1), idx_of(li, t2)
                    Jf[i1, i2] += (2.0 / sigma_r_sq) * np.real(
                        np.trace(dl[t1].conj().T @ dl[t2]))

        A = Jf[:2, :2]
        Bm = Jf[:2, 2:]
        C = Jf[2:, 2:]
        J_pos[2 * q:2 * q + 2, 2 * q:2 * q + 2] = A - Bm @ np.linalg.solve(C, Bm.T)
    return J_pos


# =====================================================================
#  Legacy expressions of an earlier iteration, for regression comparison
# =====================================================================

def legacy_fim(w, config, sc, centered):
    """Monostatic TX-derivative only; bistatic RX-angle only (superseded)."""
    B, Q, K, M = config.B, config.Q, config.K_per_cell, config.M
    sigma_r_sq = config.sigma_r_sq
    beta = sc["beta"]
    bs_xy = config.bs_positions[:, :2]
    psi = config.bs_boresight
    tgt = sc["target_positions"][:, :2]

    def vecs(b, q):
        phi = _angle(bs_xy[b], tgt[q], config.bs_boresight[b])
        if centered:
            return steering_vector(M, phi), steering_vector_derivative(M, phi)
        n = np.arange(M, dtype=np.float64)
        a = np.exp(1j * np.pi * n * np.sin(phi)) / np.sqrt(M)
        return a, 1j * np.pi * np.cos(phi) * n * a

    J = np.zeros((2 * Q, 2 * Q))
    for q in range(Q):
        for b in range(B):
            a, da = vecs(b, q)
            s = sum(np.real(np.vdot(w[b][k], np.outer(da, da.conj()) @ w[b][k]))
                    for k in range(K))
            G = sc["G"][b][q]
            J[2 * q:2 * q + 2, 2 * q:2 * q + 2] += (
                2 * abs(_beta_link(beta, b, b, q)) ** 2 / sigma_r_sq) * s * (G.T @ G)
        for b1 in range(B):
            for b2 in range(B):
                if b1 == b2:
                    continue
                a1, _ = vecs(b1, q)
                _, da2 = vecs(b2, q)
                g = sum(abs(a1.conj() @ w[b1][k]) ** 2 for k in range(K))
                G = sc["G"][b2][q]
                J[2 * q:2 * q + 2, 2 * q:2 * q + 2] += (
                    2 * abs(_beta_link(beta, b1, b2, q)) ** 2 / sigma_r_sq) * g * float(
                        np.real(da2.conj() @ da2)) * (G.T @ G)
    return J


# =====================================================================
#  Driver
# =====================================================================

def random_beamformers(config, rng):
    w = {}
    for b in range(config.B):
        w[b] = {}
        for k in range(config.K_per_cell):
            v = (rng.standard_normal(config.M)
                 + 1j * rng.standard_normal(config.M)) / np.sqrt(2)
            w[b][k] = v
        nrm = np.sqrt(sum(np.linalg.norm(w[b][k]) ** 2
                          for k in range(config.K_per_cell)))
        for k in range(config.K_per_cell):
            w[b][k] *= np.sqrt(config.P_linear) / nrm
    return w


def matched_beamformers(config, sc, rng):
    """Beams aimed at the targets: the regime where the legacy model fails hardest."""
    w = {}
    for b in range(config.B):
        w[b] = {}
        for k in range(config.K_per_cell):
            q = k % config.Q
            w[b][k] = sc["a"][b][q].copy()
        nrm = np.sqrt(sum(np.linalg.norm(w[b][k]) ** 2
                          for k in range(config.K_per_cell)))
        for k in range(config.K_per_cell):
            w[b][k] *= np.sqrt(config.P_linear) / nrm
    return w


def relerr(X, Y):
    return np.linalg.norm(X - Y) / np.linalg.norm(Y)


def main(n_seeds=5):
    cfg = ISACConfig(seed=0)
    print(f"Setup: B={cfg.B}, M={cfg.M}, K_b={cfg.K_per_cell}, Q={cfg.Q}, "
          f"ISD={cfg.isd} m, fc={cfg.fc_GHz} GHz")

    # --- array centering check ---
    a = steering_vector(cfg.M, 0.3)
    da = steering_vector_derivative(cfg.M, 0.3)
    print(f"\nArray cross term |a^H da| = {abs(a.conj() @ da):.3e}  "
          f"(must be ~0 for a centered array)")

    zero = np.zeros((2 * cfg.Q, 2 * cfg.Q))
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        sc = generate_sensing_channels(cfg, rng=rng)
        for tag, wf in (("random", random_beamformers(cfg, rng)),
                        ("matched", matched_beamformers(cfg, sc, rng))):
            J_ex = exact_fim(wf, cfg, sc)
            J_new = compute_aggregate_fim(wf, cfg, sc, J_prior=zero)
            J_old_c = legacy_fim(wf, cfg, sc, centered=True)
            J_old_u = legacy_fim(wf, cfg, sc, centered=False)
            J_eq = equivalent_fim_unknown_beta(wf, cfg, sc)
            rows.append((seed, tag, relerr(J_new, J_ex), relerr(J_old_c, J_ex),
                         relerr(J_old_u, J_ex), relerr(J_eq, J_ex)))

    print("\n" + "=" * 92)
    print(f"{'seed':>4} {'beams':>8} | {'corrected':>11} {'legacy(ctr)':>12} "
          f"{'legacy(uncr)':>13} | {'unknown-beta':>13}")
    print("-" * 92)
    for r in rows:
        print(f"{r[0]:>4} {r[1]:>8} | {r[2]:>11.2e} {r[3]:>12.3f} "
              f"{r[4]:>13.3f} | {r[5]:>13.3f}")
    print("=" * 92)
    print("columns 3-5: relative Frobenius error against the exact FIM")
    print("column 6   : relative gap of the unknown-beta equivalent FIM to the")
    print("             known-beta FIM (the modelling assumption in A3)")

    # --- nuisance-beta certificate (Van Trees Sec. 8.4.5; Godrich et al.) ---
    # The design objective uses the known-beta FIM because it preserves the
    # bilinear form that Theorem 1 and the SDR rely on.  Rigour requires showing
    # it upper-bounds the equivalent FIM obtained by treating beta as a nuisance
    # parameter, and quantifying the gap.
    print("\n" + "=" * 92)
    print("Nuisance-beta certificate: J_known >= J_equiv, and the log det gap")
    print("-" * 92)
    psd_ok = True
    gaps = {"random": [], "matched": []}
    for seed in range(n_seeds):
        rng = np.random.default_rng(2000 + seed)
        sc = generate_sensing_channels(cfg, rng=rng)
        Jp = build_j_prior(cfg.Q, cfg.prior_sigma_p)
        for tag, wf in (("random", random_beamformers(cfg, rng)),
                        ("matched", matched_beamformers(cfg, sc, rng))):
            Jk = exact_fim(wf, cfg, sc)
            Je = equivalent_fim_unknown_beta(wf, cfg, sc)
            d = (Jk - Je + (Jk - Je).T) / 2.0
            psd_ok &= bool(np.linalg.eigvalsh(d).min() >= -1e-9)
            lk = float(np.linalg.slogdet(Jk + Jp)[1])
            le = float(np.linalg.slogdet(Je + Jp)[1])
            gaps[tag].append(lk - le)
    for tag in ("random", "matched"):
        g = gaps[tag]
        print(f"  {tag:>8} beams: log det gap  mean {np.mean(g):7.5f} nat, "
              f"max {max(g):7.5f} nat")
    print(f"  J_known - J_equiv positive semidefinite everywhere tested: {psd_ok}")

    # --- gradient check ---
    rng = np.random.default_rng(77)
    sc = generate_sensing_channels(cfg, rng=rng)
    wf = random_beamformers(cfg, rng)
    Jp = 1e-3 * np.eye(2 * cfg.Q)
    J = compute_aggregate_fim(wf, cfg, sc, J_prior=Jp)
    grad = compute_sensing_gradient(wf, cfg, sc, np.linalg.inv(J))

    def U(wd):
        return float(np.linalg.slogdet(
            compute_aggregate_fim(wd, cfg, sc, J_prior=Jp))[1])

    eps = 1e-6
    worst = 0.0
    for b in range(cfg.B):
        for k in range(cfg.K_per_cell):
            for comp in (1.0, 1j):
                wd = {bb: {kk: wf[bb][kk].copy() for kk in wf[bb]} for bb in wf}
                d = np.zeros(cfg.M, dtype=complex)
                d[0] = comp
                wd[b][k] = wf[b][k] + eps * d
                up = U(wd)
                wd[b][k] = wf[b][k] - eps * d
                um = U(wd)
                fd = (up - um) / (2 * eps)
                # d/deps logdet = 2 Re{ <grad, d> } under the d/dw* convention
                an = 2.0 * np.real(np.vdot(d, grad[b][k]))
                worst = max(worst, abs(fd - an) / max(abs(fd), 1e-9))
    print(f"\nGradient check: worst relative FD error = {worst:.3e}")
    return rows


if __name__ == "__main__":
    main()

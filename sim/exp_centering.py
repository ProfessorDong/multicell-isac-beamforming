"""
exp_centering.py -- the array phase reference and the FIM decomposition.

Designs computed by Algorithm 1 are evaluated with the phase reference of every
array at its centroid (the paper's convention, a^H da = 0) and at its first
element (n = 0, ..., M-1).  The per-link Fisher information is computed from
the generic expression

    F_ij = (2 / sigma_r^2) Re tr(D_i^H D_j R),   d mu / d xi_i = D_i x,

over the full parameter vector of the link, (transmit angle, receive angle,
Re beta, Im beta), or (angle, Re beta, Im beta) for a monostatic link, so no
closed form of the paper is used to check itself.  The angle information is
then mapped to position with the Jacobians G and summed with the prior.
Reported per design:
  * log det J  (known gain) under both references;
  * log det J_eq (Schur complement over every link's beta) under both,
    which must coincide (a reference change is a position-dependent
    reparametrization of beta);
  * the monostatic information split into receive, transmit and cross parts;
  * agreement of the centered generic FIM with ISACSystem.compute_fim.

    python -m sim.exp_centering --n_mc 100
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "centering")
DESIGNS = [("J", 0.0), ("J", 0.5), ("J", 0.9), ("eq", 0.0), ("eq", 0.5)]


def _vecs(M, phi, centered):
    n = np.arange(M) - ((M - 1) / 2.0 if centered else 0.0)
    a = np.exp(1j * np.pi * n * np.sin(phi)) / np.sqrt(M)
    da = 1j * np.pi * np.cos(phi) * n * a
    return a, da


def _fim(D, R, s2):
    n = len(D)
    F = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            F[i, j] = 2.0 / s2 * np.real(np.trace(D[i].conj().T @ D[j] @ R))
    return F


def _schur(F, k):
    """Schur complement of F onto its first k coordinates."""
    A, Bm, C = F[:k, :k], F[:k, k:], F[k:, k:]
    if np.linalg.cond(C) > 1e14:
        return A.copy()
    return A - Bm @ np.linalg.solve(C, Bm.T)


def evaluate(so, w, centered):
    """Known-gain and nuisance-aware position FIMs, and the monostatic split."""
    B, Q, M = so.B, so.Q, so.M
    s2 = so.sigma_r2
    Jp = np.eye(2 * Q) / so.prior_sigma_p ** 2
    J, Je = Jp.copy(), Jp.copy()
    split = []                       # monostatic rx, tx, cross shares per (b, q)
    R = {}
    for b in range(B):
        Wb = np.stack([w[b][k].cpu().numpy() for k in w[b]], axis=1)
        R[b] = Wb @ Wb.conj().T
    for q in range(Q):
        sl = slice(2 * q, 2 * q + 2)
        for b1 in range(B):
            a1, d1 = _vecs(M, so.phi[b1, q], centered)
            G1 = so.G_mats[b1][q].cpu().numpy()
            for b2 in range(B):
                beta = so.beta[b1, b2, q]
                a2, d2 = _vecs(M, so.phi[b2, q], centered)
                G2 = so.G_mats[b2][q].cpu().numpy()
                Aout = np.outer(a2, a1.conj())
                if b1 == b2:
                    Dphi = beta * (np.outer(d1, a1.conj()) + np.outer(a1, d1.conj()))
                    F = _fim([Dphi, Aout, 1j * Aout], R[b1], s2)
                    J[sl, sl] += F[0, 0] * (G1.T @ G1)
                    Je[sl, sl] += _schur(F, 1)[0, 0] * (G1.T @ G1)
                    Drx = beta * np.outer(d1, a1.conj())
                    Dtx = beta * np.outer(a1, d1.conj())
                    Fs = _fim([Drx, Dtx], R[b1], s2)
                    tot = Fs[0, 0] + Fs[1, 1] + 2 * Fs[0, 1]
                    split.append([Fs[0, 0] / tot, Fs[1, 1] / tot, 2 * Fs[0, 1] / tot])
                else:
                    Dt = beta * np.outer(a2, d1.conj())
                    Dr = beta * np.outer(d2, a1.conj())
                    F = _fim([Dt, Dr, Aout, 1j * Aout], R[b1], s2)
                    T = np.vstack([G1, G2])                      # angles -> position
                    J[sl, sl] += T.T @ F[:2, :2] @ T
                    Je[sl, sl] += T.T @ _schur(F, 2) @ T
    return J, Je, np.mean(np.array(split), axis=0)


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    out = np.full((len(DESIGNS), 11), np.nan)
    for i, (which, eta) in enumerate(DESIGNS):
        w, _ = so.proximal_sca_wmmse(eta=eta, which="full" if which == "J" else "eq")
        Jc, Jec, sc = evaluate(so, w, True)
        Ju, Jeu, su = evaluate(so, w, False)
        Jref = so.compute_fim(w).numpy()
        Jeref = so.compute_fim(w, which="eq").numpy()
        ld = lambda X: float(np.linalg.slogdet(X)[1])
        out[i] = (ld(Jc), ld(Ju), ld(Jec), ld(Jeu),
                  float(np.linalg.norm(Jc - Jref) / np.linalg.norm(Jref)),
                  float(np.linalg.norm(Jec - Jeref) / np.linalg.norm(Jeref)),
                  float(np.linalg.norm(Jeu - Jec) / np.linalg.norm(Jec)),
                  # monostatic split, mean share over (b, q): rx and cross
                  sc[0], sc[2], su[0], su[2])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    with Pool(a.workers) as pool:
        res = pool.map(run_seed, range(a.n_mc))
    res = np.stack(res)
    np.savez(os.path.join(OUTDIR, "centering.npz"), res=res,
             designs=np.array([f"{w}_{e}" for w, e in DESIGNS]))
    cols = ["ldJ_cen", "ldJ_unc", "ldJeq_cen", "ldJeq_unc", "err_J", "err_Jeq",
            "Jeq_ref_change", "mono_rx_cen", "mono_cross_cen", "mono_rx_unc", "mono_cross_unc"]
    for i, (wh, e) in enumerate(DESIGNS):
        m = res[:, i].mean(0)
        print(f"{wh:2s} eta={e}: " + ", ".join(f"{c}={v:.4g}" for c, v in zip(cols, m)))
        print(f"      max err_J {res[:, i, 4].max():.2e}  max err_Jeq {res[:, i, 5].max():.2e}"
              f"  max Jeq change {res[:, i, 6].max():.2e}"
              f"  optimism cen {np.mean(res[:, i, 0] - res[:, i, 2]):.3f}"
              f"  unc {np.mean(res[:, i, 1] - res[:, i, 3]):.3f}")


if __name__ == "__main__":
    main()

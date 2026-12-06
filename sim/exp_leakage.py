"""
exp_leakage.py -- how the sensing gradient steers the beams (Theorem 1).

At a design returned by Algorithm 1 the stationarity condition reads
    (c_com S_b + mu_b I) w_{b,k} = c_com r_{b,k} + c_sen q_{b,k},
    S_b = sum_l alpha_l v_l |u_l|^2 h_{b,l} h_{b,l}^H  (users of BOTH cells),
so w_{b,k} = w_com + w_sen with w_sen = c_sen Phi_b^{-1} q_{b,k}.  With mu_b
estimated from the stationarity condition itself, we report
  * the share of the beam power in the sensing component,
  * how much the interference-aware inverse Phi_b^{-1} suppresses the sensing
    component's leakage to the other users of the own cell and to the users
    of the neighbouring cell, relative to the unwhitened direction q_{b,k}:
        [|h_l^H Phi^{-1} q|^2 / ||Phi^{-1} q||^2] / [|h_l^H q|^2 / ||q||^2],
  * the leakage bound |h_l^H Phi^{-1} q|^2 <= (q^H Phi^{-1} q) ||h_l||^2 /
    (mu_b + omega_l ||h_l||^2), omega_l = c_com alpha_l v_l |u_l|^2, which must
    hold at every user,
  * the share of the sensing component inside the sensing subspace S_b.

    python -m sim.exp_leakage --n_mc 100
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "leakage")
ETAS = [0.2, 0.5, 0.8]
LOG2E = 1.0 / np.log(2.0)


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    B, K, M = so.B, so.K, so.M
    KT = B * K
    out = []
    for eta in ETAS:
        w, _ = so.proximal_sca_wmmse(eta=eta)
        u, v = so.wmmse_update(w)
        J = so.compute_fim(w)
        qg = so.sensing_gradient(w, torch.linalg.inv(J))
        c_com, c_sen = eta * LOG2E, 1.0 - eta
        ut = np.array([complex(u[g]) for g in range(KT)])
        vt = np.array([float(v[g].real) for g in range(KT)])
        om = c_com * vt * np.abs(ut) ** 2                     # weights omega_l (alpha = 1)
        res = dict(share=[], supp_own=[], supp_oth=[], viol=[], insub=[], resid=[])
        for b in range(B):
            Hb = np.stack([so.h[b][g].numpy() for g in range(KT)])          # (KT, M), rows h
            S = (Hb.T * om[None, :]) @ Hb.conj()                            # sum om h h^H
            Wb = np.stack([w[b][k].numpy() for k in range(K)], axis=1)
            Qb = np.stack([qg[b][k].numpy() for k in range(K)], axis=1)
            gl = np.arange(b * K, (b + 1) * K)
            Rr = Hb[gl].T * (vt[gl] * ut[gl])[None, :]                       # r_{b,k} / eta-free
            rhs = c_com * Rr + c_sen * Qb
            lhs = S @ Wb
            mu = float(np.real(np.vdot(Wb, rhs - lhs)) / np.real(np.vdot(Wb, Wb)))
            mu = max(mu, 0.0)
            Phi = S + mu * np.eye(M)
            Wsen = c_sen * np.linalg.solve(Phi, Qb)
            Wcom = c_com * np.linalg.solve(Phi, Rr)
            res["resid"].append(np.linalg.norm(Wb - Wsen - Wcom) / np.linalg.norm(Wb))
            res["share"].append(np.sum(np.abs(Wsen) ** 2) / np.sum(np.abs(Wb) ** 2))
            # sensing subspace of BS b
            Sb = np.stack([so.a_vecs[b][q].numpy() for q in range(so.Q)]
                          + [so.da_vecs[b][q].numpy() for q in range(so.Q)], axis=1)
            Qo, _ = np.linalg.qr(Sb)
            for k in range(K):
                q = Qb[:, k]
                if np.linalg.norm(q) < 1e-300:
                    continue
                x = np.linalg.solve(Phi, q)
                res["insub"].append(np.linalg.norm(Qo.conj().T @ x) ** 2 / np.linalg.norm(x) ** 2)
                qPq = float(np.real(np.vdot(q, x)))
                for l in range(KT):
                    if l == b * K + k:
                        continue
                    h = Hb[l]
                    s_w = abs(np.vdot(h, x)) ** 2 / np.linalg.norm(x) ** 2
                    s_q = abs(np.vdot(h, q)) ** 2 / np.linalg.norm(q) ** 2
                    ratio = 10 * np.log10(max(s_w, 1e-300) / max(s_q, 1e-300))
                    (res["supp_own"] if l // K == b else res["supp_oth"]).append(ratio)
                    bound = qPq * np.linalg.norm(h) ** 2 / (mu + om[l] * np.linalg.norm(h) ** 2)
                    res["viol"].append(abs(np.vdot(h, x)) ** 2 / bound)
        out.append({k: np.array(vv) for k, vv in res.items()})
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
    save = {}
    for j, eta in enumerate(ETAS):
        for key in res[0][j]:
            save[f"eta{int(10 * eta)}_{key}"] = np.concatenate([r[j][key] for r in res])
    np.savez(os.path.join(OUTDIR, "leakage.npz"), **save)
    for eta in ETAS:
        t = f"eta{int(10 * eta)}_"
        print(f"eta={eta}: sensing share of beam power median {np.median(save[t + 'share']):.3f}; "
              f"leakage suppression median own {np.median(save[t + 'supp_own']):.1f} dB, "
              f"other cell {np.median(save[t + 'supp_oth']):.1f} dB; "
              f"bound ratio max {save[t + 'viol'].max():.3f}; in-subspace share median "
              f"{np.median(save[t + 'insub']):.3f}; fixed-point resid max {save[t + 'resid'].max():.2e}")


if __name__ == "__main__":
    main()

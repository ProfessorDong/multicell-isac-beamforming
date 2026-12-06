"""
exp_optimism.py -- how tight is the analytical optimism bound of Proposition 1(iii)?

At designs returned by Algorithm 1 under the known-gain FIM J (and, for
comparison, under J_eq) it evaluates
    Delta   = log det J - log det J_eq,
    kappa^2 = max_{b,q} |z_bq|^2 / (d_bq v_bq),
    B1      = kappa^2 (log det J - log det J_rx),
    B2      = tr(J_eq^{-1} (J - J_eq)),
and checks 0 <= Delta <= min(B1, B2).

    python -m sim.exp_optimism --n_mc 100 --workers 4
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "optimism")
ETAS = [0.0, 0.2, 0.5, 0.8, 1.0]


def kappa2(so, w):
    k2 = 0.0
    for b in range(so.B):
        Wb = np.stack([w[b][k].numpy() for k in range(so.K)], axis=1)
        R = Wb @ Wb.conj().T
        for q in range(so.Q):
            a = so.a_vecs[b][q].numpy(); da = so.da_vecs[b][q].numpy()
            v = float(np.real(a.conj() @ R @ a)); d = float(np.real(da.conj() @ R @ da))
            z = complex(da.conj() @ R @ a)
            if d > 0 and v > 0:
                k2 = max(k2, abs(z) ** 2 / (d * v))
    return k2


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    out = np.full((2, len(ETAS), 6), np.nan)
    for i, which in enumerate(("full", "eq")):
        for j, eta in enumerate(ETAS):
            w, _ = so.proximal_sca_wmmse(eta=eta, which=which)
            J = so.compute_fim(w).numpy()
            Je = so.compute_fim(w, which="eq").numpy()
            Jr = so.compute_fim(w, which="rx").numpy()
            ld = lambda X: float(np.linalg.slogdet(X)[1])
            k2 = kappa2(so, w)
            delta = ld(J) - ld(Je)
            b1 = k2 * (ld(J) - ld(Jr))
            b2 = float(np.trace(np.linalg.solve(Je, J - Je)))
            out[i, j] = (delta, k2, b1, b2, ld(J) - ld(Jr), so.compute_sum_rate(w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    with Pool(a.workers) as pool:
        res = np.stack(pool.map(run_seed, range(a.n_mc)))      # (N, 2, nE, 6)
    np.savez(os.path.join(OUTDIR, "optimism.npz"), res=res, etas=np.array(ETAS))
    for i, which in enumerate(("J-design", "Jeq-design")):
        for j, eta in enumerate(ETAS):
            d, k2, b1, b2 = res[:, i, j, 0], res[:, i, j, 1], res[:, i, j, 2], res[:, i, j, 3]
            ok = np.all((d >= -1e-9) & (d <= np.minimum(b1, b2) + 1e-9))
            print(f"{which} eta={eta}: Delta med {np.median(d):.3f} mean {d.mean():.3f} | kappa2 med {np.median(k2):.3f}"
                  f" | B1 med {np.median(b1):.3f} | B2 med {np.median(b2):.3f} | min(B1,B2)/Delta med "
                  f"{np.median(np.minimum(b1, b2) / np.maximum(d, 1e-12)):.2f} | bound holds {ok}")


if __name__ == "__main__":
    main()

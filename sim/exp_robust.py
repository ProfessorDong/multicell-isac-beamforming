"""
exp_robust.py -- sensitivity of the design to the predicted target state, and
the expected-FIM (robust) design.

The beamformers are designed at the tracker's predicted positions p_pred, while
the targets are actually at p = p_pred + e, e ~ N(0, sigma_e^2 I) per target.
For each truth we compare, at the TRUE positions,
  nominal : Algorithm 1 at p_pred (the paper's design);
  robust  : Algorithm 1 on the expected FIM J_prior + E_e[J_lik(p_pred + e)],
            the expectation replaced by S = 16 fixed draws (independent of the
            evaluation draws).  The expected FIM keeps the bilinear form, so
            Theorem 1, Algorithm 1 and the bound apply unchanged;
  oracle  : Algorithm 1 at the true positions (unattainable reference).
Reported: log det of the local FIM at the truth (J and J_eq), the RMSE proxy
there, the rate, and the Bayesian information log det(J_prior + E[J_lik]) that
enters the Van Trees bound.

    python -m sim.exp_robust --n_mc 100 --workers 16
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "robust")
SIGMAS = [10.0, 25.0, 50.0]
ETAS = [0.2, 0.5, 0.8]
N_HYP = 16
N_EVAL = 8
N_BIM = 64


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    rng = np.random.default_rng(30_000 + seed)
    p_pred = so.target_pos.copy()
    Q = so.Q

    def at_truth(w, pt):
        so.set_targets(pt)
        J = so.compute_fim(w)
        Je = so.compute_fim(w, which="eq")
        _, rm = so.compute_crb(J)
        out = (float(torch.logdet(J)), float(torch.logdet(Je)), float(np.mean(rm)))
        so.set_targets(p_pred)
        return out

    def bim(w, draws):
        Jl = torch.zeros(2 * Q, 2 * Q, dtype=torch.float64)
        for pt in draws:
            so.set_targets(pt)
            Jl += (so.compute_fim(w) - so.j_prior()) / len(draws)
        so.set_targets(p_pred)
        return float(torch.logdet(so.j_prior() + Jl))

    R = {}
    for eta in ETAS:
        w_nom, _ = so.proximal_sca_wmmse(eta=eta)
        r_nom = so.compute_sum_rate(w_nom)
        for se in SIGMAS:
            hyp = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_HYP)]
            w_rob, _ = so.proximal_sca_wmmse(eta=eta, terms=so.hypothesis_terms(hyp))
            r_rob = so.compute_sum_rate(w_rob)
            truths = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_EVAL)]
            # per truth: [nom, rob, orc] x [logdetJ, logdetJeq, rmse]
            res = np.full((N_EVAL, 3, 3), np.nan)
            r_orc = np.full(N_EVAL, np.nan)
            for t, pt in enumerate(truths):
                res[t, 0] = at_truth(w_nom, pt)
                res[t, 1] = at_truth(w_rob, pt)
                so.set_targets(pt)
                w_orc, _ = so.proximal_sca_wmmse(eta=eta)
                r_orc[t] = so.compute_sum_rate(w_orc)
                so.set_targets(p_pred)
                res[t, 2] = at_truth(w_orc, pt)
            bim_draws = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_BIM)]
            tag = f"eta{int(eta*10)}_s{int(se)}"
            R[tag] = res
            R[tag + "_rates"] = np.array([r_nom, r_rob, np.mean(r_orc)])
            R[tag + "_rate_orc"] = r_orc
            R[tag + "_bim"] = np.array([bim(w_nom, bim_draws), bim(w_rob, bim_draws)])
            # the objective each design attains in expectation (weighted, BIM-based)
            R[tag + "_fbim"] = np.array([eta * r_nom + (1 - eta) * R[tag + "_bim"][0],
                                         eta * r_rob + (1 - eta) * R[tag + "_bim"][1]])
    return R


def _worker(seed):
    f = os.path.join(OUTDIR, f"seed_{seed:05d}.npz")
    if os.path.exists(f):
        return seed, 0.0
    t0 = time.time()
    R = run_seed(seed)
    np.savez(f + ".tmp.npz", **R)
    os.replace(f + ".tmp.npz", f)
    return seed, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=8) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            el = time.time() - t0
            if n % 5 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                      flush=True)


if __name__ == "__main__":
    main()

"""
exp_robust_eq.py: the predicted-state study of exp_robust.py with every design
made and judged under the nuisance-aware FIM J_eq, and with the sensing end
eta = 0 added.

The beamformers are designed at the tracker's predicted positions p_pred, while
the targets are at p = p_pred + e, e ~ N(0, sigma_e^2 I) per target.  Each
design is scored at the TRUE positions:
  nominal : Algorithm 1 under J_eq at p_pred;
  robust  : Algorithm 1 on the expected J_eq, J_prior + E_e[J_eq,lik(p_pred + e)],
            the expectation replaced by S = 16 fixed draws (independent of the
            evaluation draws).  Each draw contributes its own projected
            derivative beams, so Algorithm 1 applies unchanged;
  oracle  : Algorithm 1 under J_eq at the true positions (unattainable reference).

Pairing with exp_robust.py.  The random stream of exp_robust.py is consumed in
the same order, so for eta = 0.2, 0.5, 0.8 the hypotheses, the truths and the
64 averaging draws are those of exp_robust.py, and its J-designs pair with the
J_eq-designs here draw by draw.  The nominal J-design is recomputed at these
eta, which checks the pairing against results/robust.  eta = 0, which
exp_robust.py does not run, comes last from the same stream, and its three
J-designs are computed here.

Stored per eta and sigma_e (tag eta{10 eta}_s{sigma_e}):
  tag         (N_EVAL, 6, 5): designs [J_eq nominal, robust, oracle, J nominal,
              robust, oracle] x [log det J, log det J_eq, mean sqrt(CRB) under J,
              the same under J_eq, sum rate] at each truth.  J robust and oracle
              are NaN for eta > 0 (exp_robust.py has them).
  tag_avg     (6, 2): log det(J_prior + E[J_lik]) and log det(J_prior + E[J_eq,lik])
              over the 64 draws, for the designs made at p_pred (NaN for oracles)
  tag_diag    (N_EVAL, 6, 3): iterations, converged, stalled of each design run
  tag_truths  (N_EVAL, Q, 2): the true positions

    python -m sim.exp_robust_eq --n_mc 100 --workers 16
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "robust_eq")
SIGMAS = [10.0, 25.0, 50.0]
ETAS = [0.2, 0.5, 0.8, 0.0]          # the first three in the order of exp_robust.py
N_HYP = 16
N_EVAL = 8
N_AVG = 64
DESIGNS = ("eq_nom", "eq_rob", "eq_orc", "J_nom", "J_rob", "J_orc")


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    rng = np.random.default_rng(30_000 + seed)                  # the stream of exp_robust.py
    p_pred = so.target_pos.copy()
    Q = so.Q

    def design(eta, which, terms=None):
        w, h = so.proximal_sca_wmmse(eta=eta, which=which, terms=terms)
        return w, [h["n_iter"], float(h["converged"]), float(h["stalled"])]

    def at_truth(w, pt):
        so.set_targets(pt)
        J = so.compute_fim(w)
        Je = so.compute_fim(w, which="eq")
        _, rm = so.compute_crb(J)
        _, rme = so.compute_crb(Je)
        out = [float(torch.logdet(J)), float(torch.logdet(Je)),
               float(np.mean(rm)), float(np.mean(rme))]
        so.set_targets(p_pred)
        return out

    def averaged(w, draws):
        L = {wh: torch.zeros(2 * Q, 2 * Q, dtype=torch.float64) for wh in ("full", "eq")}
        for pt in draws:
            so.set_targets(pt)
            for wh in L:
                L[wh] += (so.compute_fim(w, which=wh) - so.j_prior()) / len(draws)
        so.set_targets(p_pred)
        return [float(torch.logdet(so.j_prior() + L[wh])) for wh in ("full", "eq")]

    R = {}
    for eta in ETAS:
        nom = {wh: design(eta, wh) for wh in ("eq", "full")}
        for se in SIGMAS:
            # the draws of exp_robust.py, in its order: hypotheses, truths, averaging
            hyp = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_HYP)]
            truths = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_EVAL)]
            draws = [p_pred + se * rng.standard_normal((Q, 2)) for _ in range(N_AVG)]
            Ht = so.hypothesis_terms(hyp)
            fixed = {"eq_nom": nom["eq"], "J_nom": nom["full"],
                     "eq_rob": design(eta, "eq", Ht)}
            if eta == 0.0:
                fixed["J_rob"] = design(eta, "full", Ht)
            res = np.full((N_EVAL, len(DESIGNS), 5), np.nan)
            diag = np.full((N_EVAL, len(DESIGNS), 3), np.nan)
            avg = np.full((len(DESIGNS), 2), np.nan)
            for name, (w, dg) in fixed.items():
                i = DESIGNS.index(name)
                r = so.compute_sum_rate(w)
                for t, pt in enumerate(truths):
                    res[t, i] = at_truth(w, pt) + [r]
                    diag[t, i] = dg
                avg[i] = averaged(w, draws)
            for t, pt in enumerate(truths):
                so.set_targets(pt)
                orc = {"eq_orc": design(eta, "eq")}
                if eta == 0.0:
                    orc["J_orc"] = design(eta, "full")
                so.set_targets(p_pred)
                for name, (w, dg) in orc.items():
                    i = DESIGNS.index(name)
                    res[t, i] = at_truth(w, pt) + [so.compute_sum_rate(w)]
                    diag[t, i] = dg
            tag = f"eta{int(round(eta * 10))}_s{int(se)}"
            R[tag] = res
            R[tag + "_avg"] = avg
            R[tag + "_diag"] = diag
            R[tag + "_truths"] = np.stack(truths)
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

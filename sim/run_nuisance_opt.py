"""
run_nuisance_opt.py -- nuisance loss at the OPTIMIZED beamformers.

Section II-C bounds the known-coefficient FIM above the nuisance-corrected
equivalent FIM and measures the gap at target-matched and isotropic reference
beamformers.  That does not show the gap is small at the designs the algorithm
actually returns, which is what matters: the known-gain objective could reward
information that disappears once beta must be estimated.  This evaluates both
matrices at every retained operating point.

Run with:  python -m sim.run_nuisance_opt --n_mc 20
"""
import os
for _v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v,"1")
os.environ.setdefault("ISAC_DEVICE","cpu")
import argparse
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _one(args):
    seed, eta = args
    from sim.run_gpu import ISACSystem
    from sim.config import build_j_prior
    from sim.validate_fim import equivalent_fim_unknown_beta, exact_fim
    s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)

    # IMPORTANT: the FIMs must be evaluated on the SAME geometry the algorithm
    # designed against.  ISACConfig + generate_sensing_channels(seed) produces a
    # DIFFERENT target geometry than ISACSystem(seed), so a shim built from the
    # system's own arrays is used instead of re-drawing the scenario.
    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.B, cfg.Q, cfg.K_per_cell, cfg.M = s.B, s.Q, s.K, s.M
    cfg.sigma_r_sq = float(s.sigma_r2)
    cfg.bs_positions = np.asarray(s.bs_pos, dtype=float)
    if cfg.bs_positions.shape[1] == 2:
        cfg.bs_positions = np.c_[cfg.bs_positions, np.zeros(len(cfg.bs_positions))]
    cfg.bs_boresight = np.asarray(s.bs_boresight, dtype=float)
    tgt = np.asarray(s.target_pos, dtype=float)
    if tgt.shape[1] == 2:
        tgt = np.c_[tgt, np.zeros(len(tgt))]
    sc = {"target_positions": tgt, "beta": np.asarray(s.beta)}
    Jp = build_j_prior(s.Q, float(s.prior_sigma_p))
    out = []
    for e in eta:
        w, _ = s.proximal_sca_wmmse(eta=float(e))
        wn = {b: {k: w[b][k].detach().cpu().numpy() for k in range(s.K)}
              for b in range(s.B)}
        Jk = exact_fim(wn, cfg, sc) + Jp
        Je = equivalent_fim_unknown_beta(wn, cfg, sc) + Jp
        dk = np.linalg.slogdet(Jk)[1]; de = np.linalg.slogdet(Je)[1]
        ik = np.linalg.inv(Jk); ie = np.linalg.inv(Je)
        infl = [float(np.sqrt(np.trace(ie[2*q:2*q+2, 2*q:2*q+2]))
                      / np.sqrt(np.trace(ik[2*q:2*q+2, 2*q:2*q+2]))) for q in range(s.Q)]
        psd = float(np.linalg.eigvalsh(Jk - Je).min())
        out.append((float(e), float(dk - de), max(infl), psd))
    return seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=20)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    eta = np.linspace(0, 1, a.n_eta)
    from multiprocessing import Pool
    D = np.zeros((a.n_mc, a.n_eta)); I = np.zeros_like(D); P = np.zeros_like(D)
    with Pool(a.workers) as pool:
        for seed, rows in pool.imap_unordered(_one, [(s, eta) for s in range(a.n_mc)]):
            for j, (e, d, inf, psd) in enumerate(rows):
                D[seed, j], I[seed, j], P[seed, j] = d, inf, psd
    np.savez(os.path.join(RESULTS, "nuisance_optimized.npz"),
             eta=eta, logdet_gap=D, rmse_inflation=I, psd_min=P, N_MC=a.n_mc)
    print(f"nuisance loss at OPTIMIZED designs, {a.n_mc} realizations")
    print(f"  PSD ordering J >= J_eq holds everywhere: {bool((P >= -1e-9).all())}")
    print(f"{'eta':>5} {'logdet gap':>12} {'max RMSE inflation':>20}")
    for j in range(a.n_eta):
        print(f"{eta[j]:>5.2f} {np.median(D[:,j]):>12.4f} {np.median(I[:,j]):>20.4f}")
    print(f"\n  log det gap : median {np.median(D):.4f}  p90 {np.percentile(D,90):.4f}  max {D.max():.4f}")
    print(f"  RMSE inflation: median {np.median(I):.4f}  p90 {np.percentile(I,90):.4f}  max {I.max():.4f}")


if __name__ == "__main__":
    main()

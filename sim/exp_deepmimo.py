"""
exp_deepmimo.py -- ray-traced DeepMIMO O1_28 channels, narrowband and wideband.

Communication channels come from DeepMIMO O1_28 (BS 1 and BS 11 on Orbison
Avenue, ISD 462 m); the sensing geometry stays synthetic, with the same 462 m
spacing.  Per realization, at 11 weights eta:

  narrowband design : Algorithm 1 on the f = 0 channels (coherent tap sum),
                      the narrowband model of the rest of the paper;
  ... evaluated wideband : the same beams, rate averaged over N_F subcarriers
                      spanning the 100 MHz band, H(f) = sum_l h_l e^{-j2 pi f tau_l};
  wideband design   : Algorithm 1 on the subcarrier-averaged rate with one
                      precoder for the whole band (frequency-flat beamforming).
                      The WMMSE minorizer is applied per subcarrier, so the
                      closed-form update keeps its form with S_b and r_b
                      averaged over subcarriers;
plus the heuristic and time-sharing baselines and the certified bound on the
narrowband model, with the mean interference-to-noise ratio of the narrowband
design and the interference term of the bound's gap (as in exp_tightness.py).
Sensing is unaffected by the channel representation.

Algorithm 1 runs to its tolerance with a cap of MAX_ITER iterations.  On these
channels it needs hundreds of iterations where the synthetic ones need tens, so
the 300-iteration cap of the other experiments would stop most runs early.

    python -m sim.exp_deepmimo --n_mc 100 --workers 4
    python -m sim.exp_deepmimo --n_mc 100 --workers 4 --reverse   # a second process
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "deepmimo")
ETAS = np.linspace(0.0, 1.0, 11)
N_F = 64
BW = 100e6
ISD_DM = 462.0
MAX_ITER = 10000


def _wideband_class():
    import torch
    from sim.isac_core import ISACSystem

    class WidebandISAC(ISACSystem):
        """Common precoder over N_f subcarriers; rate = subcarrier average."""

        def set_wideband(self, h_wb):
            KT = self.B * self.K
            Nf = np.asarray(h_wb[0][0]).shape[0]
            H = np.zeros((Nf, self.B, KT, self.M), dtype=complex)
            for b in range(self.B):
                for g in range(KT):
                    H[:, b, g, :] = np.conj(np.asarray(h_wb[b][g]))
            self.Nf = Nf
            self.Hn = torch.tensor(H, dtype=torch.complex128)

        def _des_tot_n(self, w):
            KT = self.B * self.K
            A = torch.stack([self.Hn[:, b] @ self._Wc(w, b) for b in range(self.B)], dim=2)
            g = torch.arange(KT)
            des = A[:, g, g // self.K, g % self.K]
            tot = (torch.abs(A) ** 2).sum(dim=(2, 3)) + self.sigma2
            return des, tot

        def compute_sinr(self, w):
            des, tot = self._des_tot_n(w)
            p = torch.abs(des) ** 2
            return p / (tot - p)                                  # (Nf, KT)

        def compute_sum_rate(self, w, alpha=None):
            sinr = self.compute_sinr(w)
            al = torch.ones(sinr.shape[1], dtype=torch.float64) if alpha is None else \
                torch.as_tensor(alpha, dtype=torch.float64)
            return float(torch.mean(torch.sum(al[None, :] * torch.log2(1 + sinr), dim=1)))

        def wmmse_update(self, w):
            des, tot = self._des_tot_n(w)
            u = des / tot
            v = 1.0 / torch.clamp(1.0 - torch.abs(des) ** 2 / tot, min=1e-10)
            KT = self.B * self.K
            return {g: u[:, g] for g in range(KT)}, {g: v[:, g] for g in range(KT)}

        def _uhat_com_nat(self, wx, u, v, alpha):
            KT = self.B * self.K
            des, tot = self._des_tot_n(wx)
            ut = torch.stack([u[g] for g in range(KT)], dim=1)
            vt = torch.stack([v[g] for g in range(KT)], dim=1).real
            al = torch.as_tensor(alpha, dtype=torch.float64)
            e = (torch.abs(ut) ** 2 * tot - 2 * (ut.conj() * des).real + 1).real
            return float(torch.mean(torch.sum(al[None, :] * (torch.log(vt) - vt * e + 1.0), dim=1)))

        def _prep_update(self, w, u, v, alpha, q_grad):
            KT = self.B * self.K
            al = torch.as_tensor(alpha, dtype=torch.float64)
            ut = torch.stack([u[g] for g in range(KT)], dim=1)     # (Nf, KT)
            vt = torch.stack([v[g] for g in range(KT)], dim=1).real
            cg = al[None, :] * vt * torch.abs(ut) ** 2
            prep = {}
            for b in range(self.B):
                Hh = self.Hn[:, b]                                  # (Nf, KT, M), rows h^H
                S = torch.einsum("ngm,ng,ngl->ml", Hh.conj(), cg, Hh) / self.Nf
                S = 0.5 * (S + S.conj().T)
                lam, U = torch.linalg.eigh(S)
                lam = lam.real.clamp_min(0.0)
                gidx = torch.arange(b * self.K, (b + 1) * self.K)
                coef = al[gidx][None, :] * vt[:, gidx] * ut[:, gidx]   # (Nf, K)
                r = torch.einsum("nkm,nk->mk", Hh[:, gidx].conj(), coef) / self.Nf
                q = torch.stack([q_grad[b][k] for k in range(self.K)], dim=1)
                wt = self._Wc(w, b)
                Uh = U.conj().T
                prep[b] = dict(lam=lam, U=U, rt=Uh @ r, qt=Uh @ q, wt=Uh @ wt)
            return prep

    return WidebandISAC


_CLS = None


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    from sim.deepmimo_adapter import get_deepmimo_channels
    from sim.bounds import ConvexBound
    from sim.exp_main import heuristic_split, time_share, _evalJ, GAMMAS, TAUS
    global _CLS
    if _CLS is None:
        _CLS = _wideband_class()
    freqs = (np.arange(N_F) - (N_F - 1) / 2.0) * (BW / N_F)
    h_nb, _ = get_deepmimo_channels(seed=seed, M=16, K_per_cell=4)
    h_wb, _ = get_deepmimo_channels(seed=seed, M=16, K_per_cell=4, freqs=freqs)

    so = ISACSystem(seed=seed, isd=ISD_DM, max_iter=MAX_ITER)
    for b in range(so.B):
        for g in range(so.B * so.K):
            so.h[b][g] = torch.tensor(h_nb[b][g], dtype=torch.complex128)
    so.refresh_channels()
    wb = _CLS(seed=seed, isd=ISD_DM, max_iter=MAX_ITER)
    for b in range(wb.B):
        for g in range(wb.B * wb.K):
            wb.h[b][g] = torch.tensor(h_nb[b][g], dtype=torch.complex128)
    wb.refresh_channels()
    wb.set_wideband(h_wb)

    nE = len(ETAS)
    R = {k: np.full(nE, np.nan) for k in
         ("nb_rate", "nb_rate_wbeval", "nb_U_J", "nb_U_Jeq",
          "wb_rate", "wb_rate_nbeval", "wb_U_J", "wb_U_Jeq", "U_cert", "nb_iters", "wb_iters",
          "nb_conv", "wb_conv", "nb_inr", "nb_ifgap")}
    designs = []
    cb = ConvexBound(so)
    for j, eta in enumerate(ETAS):
        w, h = so.proximal_sca_wmmse(eta=float(eta))
        designs.append(w)
        R["nb_rate"][j] = so.compute_sum_rate(w)
        R["nb_rate_wbeval"][j] = wb.compute_sum_rate(w)
        R["nb_U_J"][j], R["nb_U_Jeq"][j] = _evalJ(so, w)
        R["nb_iters"][j] = h["n_iter"]
        R["nb_conv"][j] = float(h["converged"])
        des, tot = so._desired_total(w)
        pd = torch.abs(des) ** 2
        R["nb_inr"][j] = float(torch.mean((tot - pd - so.sigma2) / so.sigma2))
        R["nb_ifgap"][j] = float(torch.sum(torch.log2(1 + pd / so.sigma2)
                                           - torch.log2(1 + pd / (tot - pd))))
        w2, h2 = wb.proximal_sca_wmmse(eta=float(eta))
        R["wb_rate"][j] = wb.compute_sum_rate(w2)
        R["wb_rate_nbeval"][j] = so.compute_sum_rate(w2)
        R["wb_U_J"][j], R["wb_U_Jeq"][j] = _evalJ(so, w2)
        R["wb_iters"][j] = h2["n_iter"]
        R["wb_conv"][j] = float(h2["converged"])
        R["U_cert"][j], _, _ = cb.bound(float(eta), w_fallback=w)
    cache = {}
    out = np.full((len(GAMMAS), 4), np.nan)
    for i, g in enumerate(GAMMAS):
        w = heuristic_split(so, float(g), cache)
        out[i] = (so.compute_sum_rate(w),) + _evalJ(so, w) + (wb.compute_sum_rate(w),)
    R["heur"] = out
    r_so, r_co = so.compute_sum_rate(designs[0]), so.compute_sum_rate(designs[-1])
    ts = np.full((len(TAUS), 3), np.nan)
    for i, tau in enumerate(TAUS):
        w = time_share(so, designs[-1], designs[0], float(tau))
        ts[i] = (tau * r_co + (1 - tau) * r_so,) + _evalJ(so, w)
    R["ts"] = ts
    # per-subcarrier spread of the narrowband design's rate at eta = 1
    R["nb_eta1_rate_per_sc"] = torch.sum(torch.log2(1 + wb.compute_sinr(designs[-1])), dim=1).numpy()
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reverse", action="store_true",
                    help="take the seeds in descending order, so that a second process can share the range")
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    if a.reverse:
        todo = todo[::-1]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                  flush=True)


if __name__ == "__main__":
    main()

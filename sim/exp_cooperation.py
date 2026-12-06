"""
exp_cooperation.py -- where the multi-cell gain comes from, and how robust it is.

Cooperation is split into its two ingredients:
  * coordinated beamforming (CoBF): the BSs design jointly, with cross-cell CSI,
    and therefore manage inter-cell interference;
  * echo fusion: the receive BSs process each other's echoes (bistatic terms),
    which requires waveform and target-state sharing.
The four combinations are
  full   = CoBF + fusion         (joint design, all FIM terms)
  cobf   = CoBF, no fusion       (joint design, monostatic FIM only)
  fusion = fusion, no CoBF       (each BS designs alone for its own users and
                                  its own transmit terms; fused FIM)
  none   = neither               (each BS alone, monostatic FIM only)
Every design is evaluated on the true two-cell network: rates include the
inter-cell interference that uncoordinated designs ignore, and the sensing
figure is the FIM the network can actually form (fused or monostatic), under
both the known-gain J and the nuisance-aware J_eq.

Robustness:
  * imperfect CSI: designs use h_hat = h + e, e ~ CN(0, nmse ||h||^2 / M I);
    rates are evaluated on h;
  * association errors: each bistatic (link, target) return is mis-associated
    with probability p_a and gated out by the fusion center (an erasure); the
    design is either the nominal one or one that maximizes the expected FIM
    (bistatic terms weighted by 1 - p_a).
Sensing modes (monostatic-only, bistatic-only, combined) are designed and
evaluated under their own FIM.

    python -m sim.exp_cooperation --n_mc 200 --workers 16
"""
import argparse
import copy
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "cooperation")
ETAS = np.linspace(0.0, 1.0, 11)
NMSE_DB = [-20.0, -10.0, -5.0]
P_ASSOC = [0.1, 0.3, 0.5]
N_ERASE = 32


def _masked_terms(so, keep):
    """Copy of so.terms with coefficients zeroed where keep(b, t, i) is False."""
    import torch
    out = {}
    for b, t in so.terms.items():
        tt = dict(t)
        m = torch.tensor([bool(keep(b, t, i)) for i in range(t["coef"].numel())])
        tt["coef"] = t["coef"] * m
        tt.pop("col", None)
        out[b] = tt
    return out


def _view(so, b_keep, h_design, terms):
    """System copy in which only BS b_keep and its own users are visible."""
    import torch
    v = copy.copy(so)
    v.h = {b: {g: (h_design[b][g] if (b == b_keep and g // so.K == b_keep)
                   else torch.zeros_like(h_design[b][g]))
               for g in range(so.B * so.K)} for b in range(so.B)}
    v._stack_channels()
    v.design_terms = {b: (terms[b] if b == b_keep else _zero(terms[b])) for b in terms}
    return v


def _zero(t):
    tt = dict(t); tt["coef"] = t["coef"] * 0.0; tt.pop("col", None)
    return tt


def _design(so, eta, h_design, terms, joint):
    """Joint design (one problem) or per-cell designs (one problem per BS)."""
    if joint:
        v = copy.copy(so)
        v.h = h_design
        v._stack_channels()
        v.design_terms = terms
        w, h = v.proximal_sca_wmmse(eta=eta)
        return w
    # MRT start from the design channels; the hidden BS's beams are inert in a
    # view (zero channels, zero sensing terms), so they never change.
    w0 = {b: {k: (so.P / so.K) ** 0.5 * h_design[b][b * so.K + k]
                 / h_design[b][b * so.K + k].norm() for k in range(so.K)}
          for b in range(so.B)}
    w = {}
    for b in range(so.B):
        v = _view(so, b, h_design, terms)
        wb, _ = v.proximal_sca_wmmse(eta=eta, w_init=w0)
        w[b] = wb[b]
    return w


def _eval(so, w, terms_eval):
    import torch
    J = so.compute_fim(w, terms=terms_eval)
    Je = so.compute_fim(w, which="eq", terms=terms_eval)
    return so.compute_sum_rate(w), float(torch.logdet(J)), float(torch.logdet(Je))


def _noisy_channels(so, nmse_db, rng):
    import torch
    s2 = 10 ** (nmse_db / 10)
    hh = {}
    for b in range(so.B):
        hh[b] = {}
        for g in range(so.B * so.K):
            h = so.h[b][g]
            sc = float(torch.linalg.norm(h)) * (s2 / so.M / 2) ** 0.5
            e = sc * (rng.standard_normal(so.M) + 1j * rng.standard_normal(so.M))
            hh[b][g] = h + torch.tensor(e, dtype=h.dtype)
    return hh


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    allT = so.terms
    monoT = _masked_terms(so, lambda b, t, i: bool(t["mono"][i]))
    biT = _masked_terms(so, lambda b, t, i: not bool(t["mono"][i]))
    rng = np.random.default_rng(10_000 + seed)
    nE = len(ETAS)
    R = {}
    # ---- 2x2 factorial, perfect CSI
    levels = {"full": (True, allT, allT), "cobf": (True, monoT, monoT),
              "fusion": (False, allT, allT), "none": (False, monoT, monoT)}
    W_full = []
    for name, (joint, dT, eT) in levels.items():
        out = np.full((nE, 3), np.nan)
        for j, eta in enumerate(ETAS):
            w = _design(so, float(eta), so.h, dT, joint)
            out[j] = _eval(so, w, eT)
            if name == "full":
                W_full.append(w)
        R[name] = out
    # ---- sensing modes (joint design, own FIM)
    for name, T in (("mono", monoT), ("bi", biT)):
        out = np.full((nE, 3), np.nan)
        for j, eta in enumerate(ETAS):
            w = _design(so, float(eta), so.h, T, True)
            out[j] = _eval(so, w, T)
        R["mode_" + name] = out
    R["mode_both"] = R["full"]
    # ---- imperfect CSI: full vs none
    for nm in NMSE_DB:
        hh = _noisy_channels(so, nm, rng)
        for name in ("full", "none"):
            joint, dT, eT = levels[name]
            out = np.full((nE, 3), np.nan)
            for j, eta in enumerate(ETAS):
                w = _design(so, float(eta), hh, dT, joint)
                out[j] = _eval(so, w, eT)
            R[f"csi{int(nm)}_{name}"] = out
    # ---- association errors (erasures of bistatic returns)
    def erased_terms(pa):
        # one decision per bistatic return (b1, b2, q): its receive- and
        # transmit-angle terms are lost together
        keep = rng.random((so.B, so.B, so.Q)) >= pa
        return _masked_terms(so, lambda b, t, i: bool(t["mono"][i])
                             or bool(keep[b, int(t["rx_bs"][i]), int(t["blk"][i])]))

    def expected_terms(pa):
        out = {}
        for b, t in so.terms.items():
            tt = dict(t)
            tt["coef"] = t["coef"] * torch.where(t["mono"], 1.0, 1.0 - pa)
            tt.pop("col", None)
            out[b] = tt
        return out

    for pa in P_ASSOC:
        draws = [erased_terms(pa) for _ in range(N_ERASE)]
        for dname, W in (("nominal", W_full), ("aware", None)):
            out = np.full((nE, 3), np.nan)
            for j, eta in enumerate(ETAS):
                w = W[j] if W is not None else _design(so, float(eta), so.h,
                                                       expected_terms(pa), True)
                vals = np.array([_eval(so, w, T)[1:] for T in draws])
                out[j] = (so.compute_sum_rate(w),) + tuple(vals.mean(axis=0))
            R[f"assoc{int(round(100 * pa))}_{dname}"] = out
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
    ap.add_argument("--n_mc", type=int, default=200)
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
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                      flush=True)


if __name__ == "__main__":
    main()

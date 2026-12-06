"""
exp_estimation.py -- do practical position estimators attain the bounds?

Observation model (the likelihood the FIM is built from).  With X_b1 X_b1^H =
L R_x,b1 the matched-filter statistic of link (b1, b2) for target q is the
"virtual snapshot" matrix

    Y = beta a_b2(phi_b2(p)) a_b1(phi_b1(p))^H W_b1 + N,   N_ij ~ CN(0, sigma_r^2),

W_b1 = [w_b1,1 ... w_b1,K] (M x K), sigma_r^2 = sigma^2 / L.  Its FIM for p is
the known-gain J when beta is known, J_eq when beta is an unknown nuisance, and
the receive-angle-only J_rx when, in addition, the transmit structure
a_b1^H W_b1 is not exploited.  Three estimators match the three cases:

  ML-known   : max_p  sum_links  2 Re{beta^* a_r^H Z a_t} - |beta|^2 ||W^H a_t||^2
  ML-unknown : max_p  sum_links  |a_r^H Z a_t|^2 / ||W^H a_t||^2     (beta concentrated out)
  Bearing    : each receiver estimates its arrival angle from sum_b1 Y Y^H
               (unknown waveform), and the bearings are triangulated with
               inverse-variance weights,
with Z = Y W^H.  All three search a grid of +-100 m around the predicted
position and refine locally; nothing is initialized at the truth.  The prior
is not used by the estimators, so they are compared with the likelihood part
of each FIM (J - J_prior etc.).

    python -m sim.exp_estimation --n_mc 30 --workers 4
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "estimation")
ETAS = [0.0, 0.5, 0.9]
DWELLS = [64, 256, 1024, 2048, 8192]
N_TRIAL = 100
HALF = 100.0       # search half-width (m)
STEP = 2.0         # grid step (m)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _steer(M, phi):
    n = np.arange(M) - (M - 1) / 2.0
    return np.exp(1j * np.pi * np.outer(n, np.sin(np.atleast_1d(phi)))) / np.sqrt(M)


class Scene:
    """Geometry and coefficients of one realization, in numpy."""

    def __init__(self, so):
        self.so = so
        self.M, self.B, self.K, self.Q = so.M, so.B, so.K, so.Q
        self.bs, self.psi = so.bs_pos, so.bs_boresight
        self.beta = so.beta

    def angles(self, b, P):
        P = np.atleast_2d(P)
        return _wrap(np.arctan2(P[:, 1] - self.bs[b, 1], P[:, 0] - self.bs[b, 0]) - self.psi[b])

    def observe(self, W, q, p, sigma_r2, rng, beta_q=None):
        bq = self.beta[:, :, q] if beta_q is None else beta_q
        Y = {}
        for b1 in range(self.B):
            at = _steer(self.M, self.angles(b1, p))[:, 0]
            for b2 in range(self.B):
                ar = _steer(self.M, self.angles(b2, p))[:, 0]
                mean = bq[b1, b2] * np.outer(ar, at.conj() @ W[b1])
                N = (rng.standard_normal(mean.shape) + 1j * rng.standard_normal(mean.shape))
                Y[b1, b2] = mean + np.sqrt(sigma_r2 / 2) * N
        return Y

    # ---- objectives over candidate positions P (N x 2) ----
    def _lin(self, W, Y, P):
        """For each link: c = a_r^H Z a_t and d = ||W^H a_t||^2 at all P."""
        At = {b: _steer(self.M, self.angles(b, P)) for b in range(self.B)}
        out = {}
        for (b1, b2), Yl in Y.items():
            Z = Yl @ W[b1].conj().T
            c = np.sum(At[b2].conj() * (Z @ At[b1]), axis=0)
            d = np.sum(np.abs(W[b1].conj().T @ At[b1]) ** 2, axis=0)
            out[b1, b2] = (c, d)
        return out

    def obj_unknown(self, W, Y, P):
        L = self._lin(W, Y, P)
        return sum(np.abs(c) ** 2 / np.maximum(d, 1e-300) for (c, d) in L.values())

    def obj_known(self, W, Y, P, q, beta_q=None):
        bq = self.beta[:, :, q] if beta_q is None else beta_q
        L = self._lin(W, Y, P)
        tot = 0.0
        for (b1, b2), (c, d) in L.items():
            bt = bq[b1, b2]
            tot = tot + 2 * np.real(np.conj(bt) * c) - abs(bt) ** 2 * d
        return tot

    # ---- estimators ----
    def _grid_refine(self, f, p0):
        """Global grid over the gate, then three nested local grids
        (step 2 m -> 0.1 m -> 5 mm -> 0.25 mm); all vectorized."""
        c = np.asarray(p0, dtype=float)
        for half, step in ((HALF, STEP), (2.0 * STEP, 0.1), (0.2, 0.005), (0.01, 0.00025)):
            g = np.arange(-half, half + 1e-12, step)
            X, Yg = np.meshgrid(c[0] + g, c[1] + g)
            P = np.column_stack([X.ravel(), Yg.ravel()])
            c = P[int(np.argmax(f(P)))]
        return c

    def est_known(self, W, Y, q, p0, beta_q=None, prior=None):
        """ML (prior=None) or MAP with prior = (mean, sigma_p, sigma_r2)."""
        if prior is None:
            return self._grid_refine(lambda P: self.obj_known(W, Y, P, q, beta_q), p0)
        m, sp, s2 = prior
        return self._grid_refine(
            lambda P: self.obj_known(W, Y, P, q, beta_q) / s2
            - np.sum((P - m) ** 2, axis=1) / (2 * sp ** 2), p0)

    def est_unknown(self, W, Y, p0, prior=None):
        if prior is None:
            return self._grid_refine(lambda P: self.obj_unknown(W, Y, P), p0)
        m, sp, s2 = prior
        return self._grid_refine(
            lambda P: self.obj_unknown(W, Y, P) / s2
            - np.sum((P - m) ** 2, axis=1) / (2 * sp ** 2), p0)

    def est_bearing(self, W, Y, p0, weights, prior=None):
        """Arrival angle per receiver (unknown waveform), then weighted triangulation."""
        from scipy.optimize import minimize_scalar, least_squares
        phis = {}
        grid = np.linspace(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, 4001)
        A = _steer(self.M, grid)
        for b2 in range(self.B):
            S = sum(Y[b1, b2] @ Y[b1, b2].conj().T for b1 in range(self.B))
            f = np.real(np.sum(A.conj() * (S @ A), axis=0))
            i = int(np.argmax(f))
            lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            r = minimize_scalar(lambda x: -float(np.real(
                _steer(self.M, x)[:, 0].conj() @ S @ _steer(self.M, x)[:, 0])),
                bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
            phis[b2] = r.x
        sw = np.sqrt(np.array([weights[b] for b in range(self.B)]))

        def resid(p):
            r = sw * np.array([_wrap(phis[b] - self.angles(b, p)[0]) for b in range(self.B)])
            if prior is not None:
                r = np.concatenate([r, (p - prior[0]) / prior[1]])
            return r
        return least_squares(resid, p0, method="lm").x


def _lik_crb(so, w, which, q):
    import torch
    J = so.compute_fim(w, which=which) - so.j_prior()
    Jq = J[2 * q:2 * q + 2, 2 * q:2 * q + 2].detach().cpu().numpy()
    return float(np.sqrt(np.trace(np.linalg.inv(Jq))))


def _bearing_weights(so, w, q):
    """Fisher information of each receiver's arrival angle (rx terms)."""
    import torch
    wts = {}
    for b2 in range(so.B):
        tot = 0.0
        for b1 in range(so.B):
            v = float(sum(torch.abs(so.a_vecs[b1][q].conj() @ w[b1][k]) ** 2 for k in range(so.K)))
            rx = float(torch.linalg.norm(so.da_vecs[b2][q]) ** 2)
            tot += 2 * abs(so.beta[b1, b2, q]) ** 2 / so.sigma_r2 * rx * v
        wts[b2] = tot
    return wts


def _estimate_all(sc, W, Y, q, p0, wts, beta_q=None, prior=None):
    pr_b = None if prior is None else (prior[0], prior[1])
    return (sc.est_known(W, Y, q, p0.copy(), beta_q=beta_q, prior=prior),
            sc.est_unknown(W, Y, p0.copy(), prior=prior),
            sc.est_bearing(W, Y, p0.copy(), wts, prior=pr_b))


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    sc = Scene(so)
    rng = np.random.default_rng(20_000 + seed)
    L0, Q = so.dwell_L, so.Q
    p_pred = so.target_pos.copy()
    R = {}
    W_by = {}
    # ---------------- Part 1: local (truth = predicted state), ML without prior
    for dtag, which in (("J", "full"), ("Jeq", "eq")):
        for eta in ETAS:
            w, _ = so.proximal_sca_wmmse(eta=eta, which=which)
            W_by[dtag, eta] = w
            W = {b: np.column_stack([w[b][k].numpy() for k in range(so.K)]) for b in range(so.B)}
            dwells = DWELLS if (eta == 0.5 and dtag == "J") else [L0]
            # [rmse_known, rmse_unknown, rmse_bearing, crb_J, crb_Jeq, crb_Jrx]
            out = np.full((len(dwells), Q, 6), np.nan)
            raw = np.zeros((len(dwells), Q, N_TRIAL, 3))
            for i, L in enumerate(dwells):
                s2, scale = so.sigma2 / L, L / L0
                for q in range(Q):
                    p = p_pred[q]
                    crb = [_lik_crb(so, w, wh, q) / np.sqrt(scale) for wh in ("full", "eq", "rx")]
                    wts = {b: v * scale for b, v in _bearing_weights(so, w, q).items()}
                    err = np.zeros((N_TRIAL, 3))
                    for t in range(N_TRIAL):
                        Y = sc.observe(W, q, p, s2, rng)
                        for e_, pe in enumerate(_estimate_all(sc, W, Y, q, p, wts)):
                            err[t, e_] = np.sum((pe - p) ** 2)
                    out[i, q, :3] = np.sqrt(err.mean(axis=0))
                    out[i, q, 3:] = crb
                    raw[i, q] = err
            R[f"{dtag}_eta{int(eta*10)}"] = out
            R[f"{dtag}_eta{int(eta*10)}_sqerr"] = raw
    R["dwells"] = np.array(DWELLS)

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
    ap.add_argument("--n_mc", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                  flush=True)


if __name__ == "__main__":
    main()

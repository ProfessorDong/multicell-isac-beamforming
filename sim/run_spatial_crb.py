"""
run_spatial_crb.py -- spatial map of the position RMSE bound, done correctly.

The map produced by run_gpu.py was built from a FIM that (i) omitted
J_prior, (ii) used only the transmit-derivative term w^H D w and so predated
the corrected monostatic expression (12), and (iii) had no bistatic
contribution.  Without the prior the reported values are not the quantity the
manuscript defines, and they violate the invariant that Assumption 1 imposes:

    J(w) >= J_prior = sigma_p^{-2} I_2   =>   J^{-1} <= sigma_p^2 I_2
    =>   sqrt(tr J^{-1}) <= sqrt(2) sigma_p = 70.71 m at sigma_p = 50 m.

This recomputation uses the corrected aggregate FIM of (12)-(15) with the prior
and both sensing modes, holding the beamformers fixed at the balanced design
while the target location is swept.

Run with:  python -m sim.run_spatial_crb
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import argparse
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.5)
    a = ap.parse_args()

    from sim.run_gpu import ISACSystem
    from sim.channel import steering_vector, steering_vector_derivative, compute_path_loss
    import torch

    s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=a.seed, rho=0.1, max_iter=50)
    w, _ = s.proximal_sca_wmmse(eta=a.eta)
    W = {b: np.stack([w[b][k].detach().cpu().numpy() for k in range(s.K)]) for b in range(s.B)}
    Rx = {b: sum(np.outer(W[b][k], W[b][k].conj()) for k in range(s.K)) for b in range(s.B)}

    bs = np.asarray(s.bs_pos)[:, :2] if np.asarray(s.bs_pos).ndim > 1 else np.asarray(s.bs_pos)
    bore = np.asarray(s.bs_boresight) if hasattr(s, "bs_boresight") else np.zeros(s.B)
    sp = s.prior_sigma_p
    Jp = np.eye(2) / sp ** 2
    sig_r2 = s.sigma_r2

    x = np.linspace(bs[:, 0].min() - 300, bs[:, 0].max() + 300, a.n)
    y = np.linspace(bs[:, 1].min() - 300, bs[:, 1].max() + 300, a.n)
    R = np.zeros((a.n, a.n))

    for iy, py in enumerate(y):
        for ix, px in enumerate(x):
            p = np.array([px, py])
            ang, G, av, dav, c0 = {}, {}, {}, {}, {}
            for b in range(s.B):
                d = max(np.linalg.norm(p - bs[b]), 1.0)
                phi = np.arctan2(p[1] - bs[b, 1], p[0] - bs[b, 0]) - bore[b]
                phi = (phi + np.pi) % (2 * np.pi) - np.pi
                ang[b] = phi
                G[b] = np.array([[-(p[1] - bs[b, 1]) / d ** 2, (p[0] - bs[b, 0]) / d ** 2]])
                av[b] = steering_vector(s.M, phi)
                dav[b] = steering_vector_derivative(s.M, phi)
                pl = 10.0 ** (-compute_path_loss(d, s.fc_GHz, model="3gpp_uma_los") / 10.0)
                c0[b] = 2.0 * (pl * s.sigma_rcs) / sig_r2
            J = Jp.copy()
            for b1 in range(s.B):
                D1 = np.outer(dav[b1], dav[b1].conj())
                A1 = np.outer(av[b1], av[b1].conj())
                GtG1 = G[b1].T @ G[b1]
                rx1 = float(np.real(dav[b1].conj() @ dav[b1]))
                # monostatic: Psi = D + ||adot||^2 A   (eq. 12)
                sm = float(np.real(np.trace((D1 + rx1 * A1) @ Rx[b1])))
                J += c0[b1] * sm * GtG1
                for b2 in range(s.B):
                    if b2 == b1:
                        continue
                    rx2 = float(np.real(dav[b2].conj() @ dav[b2]))
                    GtG2 = G[b2].T @ G[b2]
                    # bistatic: receive-angle and transmit-angle terms (eq. 13)
                    J += c0[b1] * rx2 * float(np.real(np.trace(A1 @ Rx[b1]))) * GtG2
                    J += c0[b1] * float(np.real(np.trace(D1 @ Rx[b1]))) * GtG1
            R[iy, ix] = float(np.sqrt(np.trace(np.linalg.inv(J))))

    lim = np.sqrt(2) * sp
    assert R.max() <= lim + 1e-6, f"invariant violated: {R.max():.3f} > {lim:.3f}"
    out = os.path.join(RESULTS, "spatial_crb.npz")
    np.savez(out, x=x, y=y, rmse=R, bs=bs, sigma_p=sp, eta=a.eta, seed=a.seed,
             bound_limit=lim)
    print(f"grid {a.n}x{a.n} over {x.max()-x.min():.0f} x {y.max()-y.min():.0f} m, eta={a.eta}")
    print(f"  prior limit sqrt(2)*sigma_p = {lim:.2f} m   (invariant holds: max {R.max():.2f})")
    print(f"  median {np.median(R):.1f} m   min {R.min():.1f} m")
    for t in (20, 30, 50, 70):
        print(f"  fraction below {t:3d} m : {100*np.mean(R<t):5.1f}%")
    for b in range(len(bs)):
        X, Y = np.meshgrid(x, y)
        near = R[np.hypot(X - bs[b, 0], Y - bs[b, 1]) < 60]
        print(f"  near BS{b+1} (<60 m): min {near.min():.1f}  median {np.median(near):.1f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()

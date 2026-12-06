"""
exp_separability.py -- how well the separability conditions (S1)-(S3), on which
(A5) rests, hold in the simulated geometry.

For every realization of the synthetic geometry (same seeds as the main study):
  * target-target resolution on every link (b1, b2): the two echoes are
    resolved if their bistatic ranges d_{b1,q} + d_{b2,q} differ by more than
    the range resolution c / W, or their receive angles differ by more than
    the Rayleigh limit 2 / M in sin(phi);
  * cross-transmitter leakage: after matched filtering to BS b1's waveform the
    echo of the other BS's (independent) waveform remains as additive noise of
    relative power equal to its per-sample echo SNR,
        |beta_{b,b2,q}|^2 a^H R_b a / sigma^2  <=  |beta_{b,b2,q}|^2 P_b / sigma^2,
    bounded here with all of P_b on the target;
  * the direct BS-to-BS path that the bistatic receiver must suppress
    (free-space, both arrays' gains), relative to the per-sample noise.

    python -m sim.exp_separability --n_mc 1000
"""
import argparse
import os

os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "separability")
C_LIGHT = 3.0e8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    from sim.isac_core import ISACSystem
    os.makedirs(OUTDIR, exist_ok=True)
    rows = []
    for seed in range(a.n_mc):
        so = ISACSystem(seed=seed)
        B, M = so.B, so.M
        dr = C_LIGHT / so.bw
        ok_all, min_dr, min_ds = True, np.inf, np.inf
        for b1 in range(B):
            for b2 in range(B):
                r = so.d_bq[b1] + so.d_bq[b2]                         # (Q,)
                s = np.sin(so.phi[b2])
                for q1 in range(so.Q):
                    for q2 in range(q1 + 1, so.Q):
                        ddr, dds = abs(r[q1] - r[q2]), abs(s[q1] - s[q2])
                        min_dr, min_ds = min(min_dr, ddr), min(min_ds, dds)
                        if not (ddr > dr or dds > 2.0 / M):
                            ok_all = False
        snr_ps = np.abs(so.beta) ** 2 * so.P / so.sigma2             # (B, B, Q)
        d_bs = np.linalg.norm(so.bs_pos[0] - so.bs_pos[1]) if B > 1 else np.nan
        direct = (so.lam / (4 * np.pi * d_bs)) ** 2 * so.P / so.sigma2      # per element
        rows.append((float(ok_all), min_dr, min_ds, snr_ps.max(), np.median(snr_ps),
                     so.d_bq.min(), direct))
    R = np.array(rows)
    np.savez(os.path.join(OUTDIR, "separability.npz"), rows=R)
    print(f"N = {len(R)}")
    print(f"all links resolved (delay > c/W or angle > 2/M): {100 * R[:, 0].mean():.1f}% of realizations")
    print(f"min bistatic-range separation over links: median {np.median(R[:, 1]):.1f} m, "
          f"p10 {np.percentile(R[:, 1], 10):.1f} m")
    print(f"per-sample echo SNR (all power on target): max {R[:, 3].max():.3f}, "
          f"median of per-realization max {np.median(R[:, 3]):.3f}, median {np.median(R[:, 4]):.4f}")
    print(f"min BS-target distance {R[:, 5].min():.1f} m; direct path {10 * np.log10(R[0, 6]):.1f} dB above per-sample noise")


if __name__ == "__main__":
    main()

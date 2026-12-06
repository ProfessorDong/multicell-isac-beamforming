"""
run_parallel.py -- Seed-sharded Monte-Carlo driver.

Why shard rather than vectorize
-------------------------------
The per-iteration work is tiny (M = 16, K = 4, B = 2), so the runtime is
dominated by Python and kernel-launch overhead rather than by arithmetic: a
single worker pins one CPU core while using well under one gigabyte of the GPU.
Monte-Carlo realizations are independent and each is seeded deterministically by
its index, so distributing seeds across worker processes is exactly parallel.

Rewriting the numerics into batched tensor operations would be faster still, but
it would put the validated FIM, gradient, and backtracking code at risk of
silent numerical divergence. Given that the purpose of this rerun is to
establish correctness, that trade is not worth taking. Sharding runs the
identical, already-validated code path and is therefore bit-for-bit equivalent
to the serial run, worker count notwithstanding.

Usage
-----
    python -m sim.run_parallel --n_mc 500 --n_mc_sdr 200 --workers 16
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
SHARDS = os.path.join(RESULTS, "shards")

# Arrays whose first axis is the realization index and which therefore
# concatenate across shards.
RAW_KEYS = ["raw_rate_prop", "raw_sens_prop", "raw_rate_heur", "raw_sens_heur",
            "raw_rate_co", "raw_sens_co", "raw_rate_so", "raw_sens_so",
            "raw_rmse", "raw_sdr_values", "raw_sdr_rate_ub", "raw_sdr_sens_ub"]


def make_shards(n_total, n_workers):
    """Contiguous, disjoint seed ranges covering [0, n_total)."""
    base, rem = divmod(n_total, n_workers)
    out, start = [], 0
    for i in range(n_workers):
        cnt = base + (1 if i < rem else 0)
        if cnt:
            out.append((start, cnt))
            start += cnt
    return out


def launch(n_mc, n_mc_sdr, n_eta, workers, python, env):
    os.makedirs(SHARDS, exist_ok=True)
    plan_mc = make_shards(n_mc, workers)
    # SDR is solved on CPU by CVXPY and is far slower per seed, so it gets its
    # own shard plan over the first n_mc_sdr seeds.
    procs, tags = [], []
    for (s0, cnt) in plan_mc:
        sdr_cnt = max(0, min(cnt, n_mc_sdr - s0))
        tag = f"shards/shard_{s0:05d}"
        cmd = [python, "-u", "-m", "sim.run_mc",
               "--n_mc", str(cnt), "--seed_start", str(s0),
               "--n_eta", str(n_eta), "--tag", tag,
               "--n_mc_sdr", str(sdr_cnt)]
        if sdr_cnt == 0:
            cmd.append("--skip_sdr")
        log = open(os.path.join(SHARDS, f"shard_{s0:05d}.log"), "w")
        procs.append((s0, cnt, subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                                                stderr=subprocess.STDOUT, env=env), log))
        tags.append((s0, cnt, tag, sdr_cnt))
    return procs, tags


def merge(tags, n_eta, out_tag):
    from sim.stats import bootstrap_ci, paired_diff, dominance_test

    parts = {k: [] for k in RAW_KEYS}
    for (s0, cnt, tag, sdr_cnt) in sorted(tags):
        f = os.path.join(RESULTS, tag + ".npz")
        if not os.path.exists(f):
            raise FileNotFoundError(f"missing shard output: {f}")
        d = np.load(f, allow_pickle=True)
        for k in RAW_KEYS:
            if k not in d:
                continue
            arr = d[k]
            if k.startswith("raw_sdr") and sdr_cnt == 0:
                continue
            parts[k].append(arr)
    raw = {k: np.concatenate(v, axis=0) for k, v in parts.items() if v}

    save = {}
    for k, v in raw.items():
        save[k] = v

    def put(name, arr, axis=0):
        m, lo, hi = bootstrap_ci(arr, axis=axis)
        save[name + "_mean"] = m
        save[name + "_ci_lo"] = lo
        save[name + "_ci_hi"] = hi
        save[name + "_std"] = np.nanstd(arr, axis=axis)
        save[name] = m                       # legacy single-curve field

    put("rate_proposed", raw["raw_rate_prop"])
    put("sensing_proposed", raw["raw_sens_prop"])
    put("rate_heuristic", raw["raw_rate_heur"])
    put("sensing_heuristic", raw["raw_sens_heur"])
    put("rate_commonly", raw["raw_rate_co"][:, None])
    put("sensing_commonly", raw["raw_sens_co"][:, None])
    put("rate_senseonly", raw["raw_rate_so"][:, None])
    put("sensing_senseonly", raw["raw_sens_so"][:, None])
    if "raw_sdr_values" in raw:
        put("sdr_objective", raw["raw_sdr_values"])
        put("rate_sdr", raw["raw_sdr_rate_ub"])
        put("sensing_sdr", raw["raw_sdr_sens_ub"])

    rmse = raw["raw_rmse"]                                   # (N, n_eta, Q)
    m, lo, hi = bootstrap_ci(rmse, axis=0)
    save["rmse_bound_mean"] = m.T
    save["rmse_bound_ci_lo"] = lo.T
    save["rmse_bound_ci_hi"] = hi.T
    save["rmse_bound_std"] = np.nanstd(rmse, axis=0).T
    save["rmse_bound"] = m.T
    save["sum_rate"] = save["rate_proposed_mean"]
    save["sum_rate_std"] = save["rate_proposed_std"]

    # Time-sharing baseline.  Throughput is linear in the time fraction but the
    # SENSING utility is not: Fisher information adds over dwell time, its
    # log-determinant does not.  Interpolating log det linearly (as an earlier
    # iteration did) drives a negative utility toward zero and produces a
    # baseline that is unachievable.  See sim/timeshare.py.
    ts_file = os.path.join(RESULTS, "timeshare.npz")
    if os.path.exists(ts_file):
        from sim.timeshare import timeshare_curve
        t = np.load(ts_file, allow_pickle=True)
        tau, rts, sts = timeshare_curve(
            t["raw_J_so"], t["raw_R_co"], float(t["prior_sigma_p"]),
            J_co=t["raw_J_co"] if "raw_J_co" in t.files else None)
        save["rate_ts"] = np.nanmean(rts, axis=0)
        save["sensing_ts"] = np.nanmean(sts, axis=0)
        save["raw_rate_ts"] = rts
        save["raw_sensing_ts"] = sts
    else:
        raise FileNotFoundError(
            "results/timeshare.npz missing; run `python -m sim.timeshare` first. "
            "The linear-in-log-det fallback is incorrect and is not used.")
    # eta_values must be stored: the Fig. 1 bound envelope is keyed on it, and
    # its absence silently removed the bound curve from the figure.
    save["eta_values"] = np.linspace(0.0, 1.0, n_eta)
    save["N_MC"] = raw["raw_rate_prop"].shape[0]
    save["N_MC_SDR"] = raw["raw_sdr_values"].shape[0] if "raw_sdr_values" in raw else 0

    np.savez(os.path.join(RESULTS, out_tag + ".npz"), **save)
    np.savez(os.path.join(RESULTS, "crb_vs_rate.npz"),
             sum_rate=save["rate_proposed_mean"],
             sum_rate_std=save["rate_proposed_std"],
             rmse_bound=save["rmse_bound_mean"],
             rmse_bound_std=save["rmse_bound_std"],
             rmse_bound_ci_lo=save["rmse_bound_ci_lo"],
             rmse_bound_ci_hi=save["rmse_bound_ci_hi"])
    return save, raw


def report(save, raw, n_eta):
    from sim.stats import paired_diff
    N = save["N_MC"]
    print("\n" + "=" * 78)
    print(f"MERGED RESULT   N_MC = {N}   N_MC_SDR = {save['N_MC_SDR']}")
    print("=" * 78)
    eta = np.linspace(0, 1, n_eta)

    print("\nProposed: sum rate and sensing utility, bootstrap 95% CI")
    print(f"{'eta':>5} {'rate mean':>10} {'95% CI':>22} {'U_sen mean':>11} {'95% CI':>22}")
    for j in range(n_eta):
        print(f"{eta[j]:>5.2f} {save['rate_proposed_mean'][j]:>10.4f} "
              f"[{save['rate_proposed_ci_lo'][j]:>9.4f},{save['rate_proposed_ci_hi'][j]:>9.4f}] "
              f"{save['sensing_proposed_mean'][j]:>11.4f} "
              f"[{save['sensing_proposed_ci_lo'][j]:>9.4f},{save['sensing_proposed_ci_hi'][j]:>9.4f}]")

    if "raw_sdr_values" in raw:
        ns = raw["raw_sdr_values"].shape[0]
        obj_p = (eta[None, :] * raw["raw_rate_prop"][:ns]
                 + (1 - eta)[None, :] * raw["raw_sens_prop"][:ns])
        pd = paired_diff(raw["raw_sdr_values"], obj_p)
        print(f"\nSDR outer bound minus proposed objective, PAIRED on the same "
              f"{ns} realizations")
        print(f"{'eta':>5} {'gap mean':>10} {'95% CI':>22} {'bound holds':>12}")
        for j in range(n_eta):
            print(f"{eta[j]:>5.2f} {pd['mean'][j]:>10.4f} "
                  f"[{pd['lo'][j]:>9.4f},{pd['hi'][j]:>9.4f}] "
                  f"{100*pd['win_frac'][j]:>11.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=500)
    ap.add_argument("--n_mc_sdr", type=int, default=200)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", type=str, default="pareto_frontier")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--python", type=str,
                    default=os.path.expanduser("~/anaconda3/envs/wcomsic/bin/python"))
    a = ap.parse_args()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    # Measured on this machine: 1.03 s/seed on one CPU core against 4.10 s/seed
    # on the RTX 4090.  With M = 16 the kernels are far too small to amortize
    # launch overhead, and 8 concurrent GPU workers drove utilization to 99
    # percent while slowing each worker by roughly an order of magnitude, so
    # GPU process-parallelism was net slower than serial.  The CPU path agrees
    # with the CUDA path to 2.6e-14 relative, so this is a scheduling choice
    # and not a change of numerics.
    env["ISAC_DEVICE"] = a.device
    # Each worker is single-threaded on the host; oversubscribing BLAS would
    # make the workers fight for the same cores.
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"

    t0 = time.time()
    print(f"sharding {a.n_mc} seeds over {a.workers} workers "
          f"(SDR on the first {a.n_mc_sdr})", flush=True)
    procs, tags = launch(a.n_mc, a.n_mc_sdr, a.n_eta, a.workers, a.python, env)
    bad = []
    for (s0, cnt, pr, log) in procs:
        rc = pr.wait()
        log.close()
        print(f"  shard seed {s0:>5}..{s0+cnt-1:<5} rc={rc}", flush=True)
        if rc != 0:
            bad.append(s0)
    if bad:
        raise SystemExit(f"shards failed: {bad}; see {SHARDS}/*.log")

    save, raw = merge(tags, a.n_eta, a.tag)
    report(save, raw, a.n_eta)
    print(f"\nwall clock {time.time()-t0:.0f}s -> {RESULTS}/{a.tag}.npz")


if __name__ == "__main__":
    main()

"""
run_rest.py -- Run the remaining experiment suites concurrently on CPU.

The Pareto sweep (sim.run_parallel) is sharded by seed because it is the single
heaviest job. The remaining suites are individually cheaper but mutually
independent, so they are run as concurrent processes instead, one per suite.
Each suite is internally serial, so wall clock is set by the slowest suite
rather than by their sum.

Every suite runs on CPU for the reason documented in sim/run_parallel.py: with
M = 16 the kernels are far too small to amortize GPU launch overhead, and the
CPU path agrees with the CUDA path to 2.6e-14 relative.

Seed counts are uniform across suites (ISAC_NMC), so that every figure rests on
the same amount of evidence. An earlier iteration used 15 to 25 seeds
depending on the experiment, which made error bands incomparable between
figures.

Usage
-----
    python -m sim.run_rest --n_mc 200
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "results", "logs")

SUITES = [
    ("run_mc_all", ["-m", "sim.run_mc_all"]),
    ("run_mc_extensions", ["-m", "sim.run_mc_extensions"]),
    ("run_mc_deepmimo", ["-m", "sim.run_mc_deepmimo"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=200)
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--python", type=str,
                    default=os.path.expanduser("~/anaconda3/envs/wcomsic/bin/python"))
    a = ap.parse_args()

    os.makedirs(LOGS, exist_ok=True)
    env = dict(os.environ)
    env["ISAC_DEVICE"] = a.device
    env["ISAC_NMC"] = str(a.n_mc)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "2"

    t0 = time.time()
    procs = []
    for name, args in SUITES:
        log = open(os.path.join(LOGS, name + ".log"), "w")
        pr = subprocess.Popen([a.python, "-u"] + args, cwd=ROOT, env=env,
                              stdout=log, stderr=subprocess.STDOUT)
        procs.append((name, pr, log))
        print(f"launched {name} (pid {pr.pid})", flush=True)

    fail = []
    for name, pr, log in procs:
        rc = pr.wait()
        log.close()
        print(f"  {name:<20} rc={rc}  ({time.time()-t0:.0f}s)", flush=True)
        if rc != 0:
            fail.append(name)
    print(f"\nwall clock {time.time()-t0:.0f}s")
    if fail:
        print(f"FAILED: {fail}  (see {LOGS}/*.log)")
        sys.exit(1)


if __name__ == "__main__":
    main()

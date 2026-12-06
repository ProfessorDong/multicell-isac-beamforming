#!/usr/bin/env python3
"""
run_mc_deepmimo.py -- DeepMIMO-driven Monte-Carlo runner.

Replays the Pareto-frontier + CRB + cooperation experiments on real
ray-traced channels from the DeepMIMO O1_28 scenario (Sec VIII-K of the
paper).

The sensing geometry (target positions, FIM matrices) remains synthetic
because DeepMIMO does not natively provide target RCS/sensing channels;
only the downlink communication channels h[b][g] are replaced.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_mc import main as mc_main  # noqa: E402
from deepmimo_adapter import get_deepmimo_channels  # noqa: E402


def load_deepmimo_channel_set(n_seeds: int, M: int = 16, K_per_cell: int = 4):
    """Produce a dict  {seed -> h[b][g]}  of numpy channels from DeepMIMO."""
    channels = {}
    for seed in range(n_seeds):
        h, _ = get_deepmimo_channels(seed=seed, M=M, K_per_cell=K_per_cell)
        channels[seed] = h
    return channels


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n_mc", type=int, default=100)
    p.add_argument("--n_mc_sdr", type=int, default=10)
    p.add_argument("--n_eta", type=int, default=11)
    p.add_argument("--skip_sdr", action="store_true")
    args = p.parse_args()

    print("=" * 70)
    print("Loading DeepMIMO O1_28 ray-traced channels for MC...")
    print("=" * 70)
    # Expensive ray-tracing load happens once; all MC seeds re-use the
    # scenario cache and just pick different user subsets.
    deepmimo_channels = load_deepmimo_channel_set(max(args.n_mc, args.n_mc_sdr),
                                                  M=16, K_per_cell=4)
    print(f"Loaded {len(deepmimo_channels)} DeepMIMO channel realisations.")
    mc_main(N_MC=args.n_mc, N_MC_SDR=args.n_mc_sdr, n_eta=args.n_eta,
            run_sdr=not args.skip_sdr,
            deepmimo_channels=deepmimo_channels,
            tag="pareto_frontier_deepmimo")

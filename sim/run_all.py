"""
run_all.py -- Master script for Multi-Cell ISAC Pareto-Optimal Beamforming simulation.

Runs all experiments:
  1. Pareto frontier via weighted-sum sweep
  2. Pareto frontier via epsilon-constraint sweep
  3. Baseline comparisons (comm-only, sensing-only, heuristic, time-sharing)
  4. SDR upper bound (for small M only)
  5. Convergence analysis

Saves results to sim/results/ as .npz files.
Calls plotting scripts if available.

Usage:
    python -m sim.run_all
"""

import os
import sys
import time
from typing import Dict, Optional

import numpy as np

from .config import ISACConfig, make_config
from .channel import generate_channels, generate_sensing_channels
from .fim import compute_aggregate_fim, compute_sensing_utility, compute_crb
from .wmmse import compute_sum_rate
from .algorithm import proximal_sca_wmmse, epsilon_constraint_algorithm
from .baselines import comm_only_wmmse, sensing_only, heuristic_power_split, time_sharing
from .pareto import sweep_weighted_sum, sweep_epsilon_constraint, compute_pareto_frontier


# =====================================================================
#  Result directory
# =====================================================================

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _ensure_results_dir():
    """Create results directory if it doesn't exist."""
    os.makedirs(RESULTS_DIR, exist_ok=True)


# =====================================================================
#  Experiment 1: Pareto frontier via weighted-sum sweep
# =====================================================================

def run_pareto_weighted_sum(config, channels, sensing_channels, alpha=None):
    """Run Pareto frontier via weighted-sum sweep and save results."""
    print("\n" + "=" * 60)
    print("Experiment 1: Pareto Frontier (Weighted-Sum Sweep)")
    print("=" * 60)

    eta_values = np.linspace(0.0, 1.0, 21)
    result = sweep_weighted_sum(
        config, channels, sensing_channels,
        eta_values=eta_values, alpha=alpha, verbose=True
    )

    _ensure_results_dir()
    np.savez(
        os.path.join(RESULTS_DIR, "pareto_weighted_sum.npz"),
        eta_values=result["eta_values"],
        u_com=result["u_com"],
        u_sen=result["u_sen"],
        objectives=result["objectives"],
        pareto_points=result["pareto_points"],
    )

    print(f"\nPareto points ({len(result['pareto_points'])} found):")
    for pt in result["pareto_points"]:
        print(f"  U_com={pt[0]:.4f}, U_sen={pt[1]:.4f}")

    return result


# =====================================================================
#  Experiment 2: Pareto frontier via epsilon-constraint sweep
# =====================================================================

def run_pareto_epsilon_constraint(config, channels, sensing_channels, alpha=None):
    """Run Pareto frontier via epsilon-constraint sweep and save results."""
    print("\n" + "=" * 60)
    print("Experiment 2: Pareto Frontier (Epsilon-Constraint Sweep)")
    print("=" * 60)

    result = sweep_epsilon_constraint(
        config, channels, sensing_channels,
        alpha=alpha, verbose=True
    )

    _ensure_results_dir()
    np.savez(
        os.path.join(RESULTS_DIR, "pareto_epsilon_constraint.npz"),
        epsilon_values=result["epsilon_values"],
        u_com=result["u_com"],
        u_sen=result["u_sen"],
        feasible=result["feasible"],
        pareto_points=result["pareto_points"],
    )

    print(f"\nPareto points ({len(result['pareto_points'])} found):")
    for pt in result["pareto_points"]:
        print(f"  U_com={pt[0]:.4f}, U_sen={pt[1]:.4f}")

    return result


# =====================================================================
#  Experiment 3: Baseline comparisons
# =====================================================================

def run_baselines(config, channels, sensing_channels, alpha=None):
    """Run all baselines and save results."""
    print("\n" + "=" * 60)
    print("Experiment 3: Baseline Comparisons")
    print("=" * 60)

    N_users = config.B * config.K_per_cell
    if alpha is None:
        alpha = {idx: 1.0 for idx in range(N_users)}

    results = {}

    # --- Comm-only WMMSE ---
    print("\n--- Comm-only WMMSE ---")
    t0 = time.time()
    w_comm, hist_comm = comm_only_wmmse(config, channels, alpha, verbose=True)
    t_comm = time.time() - t0
    J_comm = compute_aggregate_fim(w_comm, config, sensing_channels)
    u_sen_comm = compute_sensing_utility(J_comm)
    results["comm_only"] = {
        "u_com": hist_comm["sum_rate"][-1],
        "u_sen": u_sen_comm,
        "time": t_comm,
    }
    print(f"  U_com={results['comm_only']['u_com']:.4f}, "
          f"U_sen={u_sen_comm:.4f}, time={t_comm:.2f}s")

    # --- Sensing-only ---
    print("\n--- Sensing-only ---")
    t0 = time.time()
    w_sens, hist_sens = sensing_only(config, sensing_channels, verbose=True)
    t_sens = time.time() - t0
    # Evaluate comm utility of sensing-only beamformers (should be very low)
    u_com_sens = compute_sum_rate(w_sens, channels, config, alpha)
    results["sensing_only"] = {
        "u_com": u_com_sens,
        "u_sen": hist_sens["sens_utility"][-1],
        "time": t_sens,
    }
    print(f"  U_com={u_com_sens:.4f}, "
          f"U_sen={results['sensing_only']['u_sen']:.4f}, time={t_sens:.2f}s")

    # --- Heuristic power split ---
    print("\n--- Heuristic Power Split ---")
    gamma_values = [0.3, 0.5, 0.7]
    results["heuristic"] = {}
    for gamma in gamma_values:
        t0 = time.time()
        w_heur, u_com_h, u_sen_h = heuristic_power_split(
            config, channels, sensing_channels, gamma=gamma, alpha=alpha, verbose=True
        )
        t_heur = time.time() - t0
        results["heuristic"][gamma] = {
            "u_com": u_com_h,
            "u_sen": u_sen_h,
            "time": t_heur,
        }

    # --- Time sharing ---
    print("\n--- Time Sharing ---")
    tau_values = np.linspace(0.0, 1.0, 11)
    ts_u_com = np.zeros(len(tau_values))
    ts_u_sen = np.zeros(len(tau_values))

    for i, tau in enumerate(tau_values):
        u_com_ts, u_sen_ts, _ = time_sharing(
            config, channels, sensing_channels, tau=tau, alpha=alpha,
            verbose=(i == 0 or i == len(tau_values) - 1)
        )
        ts_u_com[i] = u_com_ts
        ts_u_sen[i] = u_sen_ts
        print(f"  tau={tau:.1f}: U_com={u_com_ts:.4f}, U_sen={u_sen_ts:.4f}")

    results["time_sharing"] = {
        "tau_values": tau_values,
        "u_com": ts_u_com,
        "u_sen": ts_u_sen,
    }

    # --- Save ---
    _ensure_results_dir()

    # Convert heuristic results for saving
    heur_gammas = np.array(gamma_values)
    heur_u_com = np.array([results["heuristic"][g]["u_com"] for g in gamma_values])
    heur_u_sen = np.array([results["heuristic"][g]["u_sen"] for g in gamma_values])

    np.savez(
        os.path.join(RESULTS_DIR, "baselines.npz"),
        comm_only_u_com=results["comm_only"]["u_com"],
        comm_only_u_sen=results["comm_only"]["u_sen"],
        sensing_only_u_com=results["sensing_only"]["u_com"],
        sensing_only_u_sen=results["sensing_only"]["u_sen"],
        heuristic_gammas=heur_gammas,
        heuristic_u_com=heur_u_com,
        heuristic_u_sen=heur_u_sen,
        ts_tau=tau_values,
        ts_u_com=ts_u_com,
        ts_u_sen=ts_u_sen,
    )

    return results


# =====================================================================
#  Experiment 4: SDR upper bound (small M only)
# =====================================================================

def run_sdr_benchmark(config, channels, sensing_channels, alpha=None):
    """Run SDR upper bound and save results."""
    print("\n" + "=" * 60)
    print("Experiment 4: SDR Upper Bound")
    print("=" * 60)

    if config.M > 16:
        print(f"  Skipping SDR: M={config.M} > 16 (too slow for SDP)")
        return None

    try:
        from .sdr_benchmark import sdr_upper_bound
    except ImportError as e:
        print(f"  Skipping SDR: {e}")
        return None

    eta_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    results = {}

    for eta in eta_values:
        print(f"\n--- SDR with eta={eta:.2f} ---")
        t0 = time.time()
        sdr_result = sdr_upper_bound(
            config, channels, sensing_channels,
            eta=eta, alpha=alpha, verbose=True
        )
        t_sdr = time.time() - t0
        results[eta] = sdr_result
        results[eta]["time"] = t_sdr
        print(f"  Time: {t_sdr:.2f}s")

    _ensure_results_dir()
    sdr_etas = np.array(eta_values)
    sdr_ub = np.array([results[e]["upper_bound"] for e in eta_values])
    sdr_u_com = np.array([results[e]["comm_utility"] for e in eta_values])
    sdr_u_sen = np.array([results[e]["sens_utility"] for e in eta_values])

    np.savez(
        os.path.join(RESULTS_DIR, "sdr_benchmark.npz"),
        eta_values=sdr_etas,
        upper_bounds=sdr_ub,
        extracted_u_com=sdr_u_com,
        extracted_u_sen=sdr_u_sen,
    )

    return results


# =====================================================================
#  Experiment 5: Convergence analysis
# =====================================================================

def run_convergence_analysis(config, channels, sensing_channels, alpha=None):
    """Run convergence analysis for the proximal SCA-WMMSE algorithm."""
    print("\n" + "=" * 60)
    print("Experiment 5: Convergence Analysis")
    print("=" * 60)

    eta_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    convergence_data = {}

    for eta in eta_values:
        print(f"\n--- Convergence for eta={eta:.2f} ---")
        w_opt, history = proximal_sca_wmmse(
            config, channels, sensing_channels,
            eta=eta, alpha=alpha, verbose=True
        )
        convergence_data[eta] = history
        print(f"  Final: obj={history['objective'][-1]:.6f}, "
              f"iters={len(history['objective'])}")

    _ensure_results_dir()
    save_dict = {}
    for eta in eta_values:
        key = f"eta_{eta:.2f}".replace(".", "p")
        save_dict[f"{key}_obj"] = np.array(convergence_data[eta]["objective"])
        save_dict[f"{key}_ucom"] = np.array(convergence_data[eta]["comm_utility"])
        save_dict[f"{key}_usen"] = np.array(convergence_data[eta]["sens_utility"])

    np.savez(os.path.join(RESULTS_DIR, "convergence.npz"), **save_dict)

    return convergence_data


# =====================================================================
#  Plotting (calls external plot scripts if available)
# =====================================================================

def run_plots():
    """Call plotting scripts from sim/plots/ if they exist."""
    plots_dir = os.path.join(os.path.dirname(__file__), "plots")

    plot_scripts = [
        "fig_pareto.py",
        "fig_convergence.py",
        "fig_crb.py",
        "fig_beampattern.py",
        "fig_antennas.py",
        "fig_targets.py",
        "fig_cooperation.py",
        "fig_overhead.py",
        "fig_mono_bi.py",
        "fig_heatmap.py",
    ]

    for script in plot_scripts:
        script_path = os.path.join(plots_dir, script)
        if os.path.exists(script_path):
            print(f"\nRunning {script}...")
            try:
                exec(open(script_path).read(), {"__name__": "__main__"})
            except Exception as e:
                print(f"  Warning: {script} failed with {e}")
        else:
            print(f"  Plot script {script} not found, skipping.")


# =====================================================================
#  Main function
# =====================================================================

def main():
    """
    Master simulation script.

    Sets up configuration, generates channels, runs all experiments,
    saves results, and calls plotting scripts.
    """
    print("=" * 60)
    print("Multi-Cell ISAC Pareto-Optimal Beamforming Simulation")
    print("=" * 60)

    # ---- Configuration ----
    config = make_config(
        B=2,
        M=8,
        K_per_cell=2,
        Q=2,
        seed=42,
        max_iter=100,
        tol=1e-5,
        rho=0.1,
    )

    print(f"\nSystem configuration:")
    print(f"  B={config.B} BSs, M={config.M} antennas, "
          f"K={config.K_per_cell} users/cell, Q={config.Q} targets")
    print(f"  P_b={config.P_dBm:.1f} dBm = {config.P_linear:.2f} W")
    print(f"  Noise power: {config.noise_power:.2e} W")
    print(f"  Proximal rho={config.rho}, max_iter={config.max_iter}, tol={config.tol}")

    # ---- Generate channels ----
    print("\nGenerating channels...")
    rng = np.random.default_rng(config.seed)

    channels = generate_channels(config, rng=rng)
    sensing_channels = generate_sensing_channels(config, rng=rng)

    print(f"  Communication channels: h[b][g] for {config.B} BSs x "
          f"{config.K_total} users")
    print(f"  Sensing channels: {config.B} BSs x {config.Q} targets")
    print(f"  Target positions:\n{sensing_channels['target_positions']}")

    # ---- Default user weights ----
    N_users = config.K_total
    alpha = {idx: 1.0 for idx in range(N_users)}

    # ---- Run experiments ----
    t_start = time.time()

    # Experiment 1: Pareto frontier (weighted-sum)
    pareto_ws = run_pareto_weighted_sum(config, channels, sensing_channels, alpha)

    # Experiment 2: Pareto frontier (epsilon-constraint)
    pareto_ec = run_pareto_epsilon_constraint(config, channels, sensing_channels, alpha)

    # Experiment 3: Baselines
    baselines = run_baselines(config, channels, sensing_channels, alpha)

    # Experiment 4: SDR benchmark (only for small M)
    sdr_results = run_sdr_benchmark(config, channels, sensing_channels, alpha)

    # Experiment 5: Convergence
    conv_results = run_convergence_analysis(config, channels, sensing_channels, alpha)

    t_total = time.time() - t_start

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"Total time: {t_total:.1f}s")
    print(f"Results saved to: {os.path.abspath(RESULTS_DIR)}")

    # Print summary table
    print("\n--- Pareto Frontier Summary ---")
    if pareto_ws["pareto_points"].shape[0] > 0:
        print("Weighted-sum Pareto points:")
        for pt in pareto_ws["pareto_points"]:
            print(f"  U_com={pt[0]:.4f}  U_sen={pt[1]:.4f}")

    print("\n--- Baseline Summary ---")
    print(f"  Comm-only:    U_com={baselines['comm_only']['u_com']:.4f}  "
          f"U_sen={baselines['comm_only']['u_sen']:.4f}")
    print(f"  Sensing-only: U_com={baselines['sensing_only']['u_com']:.4f}  "
          f"U_sen={baselines['sensing_only']['u_sen']:.4f}")
    for gamma in baselines["heuristic"]:
        h = baselines["heuristic"][gamma]
        print(f"  Heuristic (gamma={gamma}): U_com={h['u_com']:.4f}  "
              f"U_sen={h['u_sen']:.4f}")

    # ---- Plotting ----
    print("\n--- Generating Plots ---")
    run_plots()

    return {
        "config": config,
        "pareto_ws": pareto_ws,
        "pareto_ec": pareto_ec,
        "baselines": baselines,
        "sdr": sdr_results,
        "convergence": conv_results,
    }


# =====================================================================
#  Entry point
# =====================================================================

if __name__ == "__main__":
    main()

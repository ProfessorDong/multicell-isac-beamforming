# Monostatic and Bistatic Fisher Information for Multi-Cell ISAC Beamforming

Code and result arrays for the paper of the same title by Liang Dong (Baylor
University).

Every number in the paper is computed from arrays saved under `sim/results/`,
except the numerical check of the closed-form FIM, which `sim/validate_fim.py`
prints. The tables below map each figure, table and claim to the script that
produces it and the directory it writes, and

```bash
python -m sim.report            # or: python -m sim.report tightness centering ...
```

recomputes the reported numbers from those arrays, study by study, so that any
number can be checked without rerunning anything.

## Environment

```bash
conda create -n isac python=3.11 && conda activate isac
pip install -r requirements.txt
```

The model, the Fisher information and Algorithm 1 are implemented once, in
`sim/isac_core.py`. The convex outer bounds are in `sim/bounds.py` (known path
gains, FIM `J`) and `sim/bounds_eq.py` (unknown path gains, nuisance-aware FIM
`J_eq`). Every experiment imports them, so the function the algorithm climbs,
the function the bound certifies and the function the figures plot cannot
disagree.

The experiments run on CPU with one BLAS thread per worker process
(`ISAC_DEVICE=cpu`; PyTorch with CUDA also works). The convex programs use
CVXPY with CLARABEL, falling back to SCS.

## Running an experiment

Each experiment is a module with a fixed seed range. It writes one `.npz` per
realization into its own directory as soon as that realization finishes, so an
interrupted run resumes where it stopped:

```bash
python -m sim.exp_main --n_mc 1000 --workers 18
```

Run every module from the repository root; the DeepMIMO experiment also needs
the `O1_28` scenario files (see below).

## Figures and tables

The figures are TikZ/PGFPlots, generated from the saved arrays:

```bash
python sim/plots/tikz/gen_tikz.py [tradeoff|cooperation|deepmimo]
cd sim/plots/tikz && pdflatex fig_pareto_tikz.tex      # and the others
```

| Item | Content | Script | Results |
|---|---|---|---|
| Fig. 1 | Tradeoff under `J` and `J_eq`, certified outer bound, baselines | `exp_main.py` | `main/` |
| Fig. 2(a) | Cooperation levels: full, echo fusion only, coordinated beamforming only, none, bistatic only | `exp_coop_eq.py` | `coop_eq/` |
| Fig. 2(b) | Cooperation gain under CSI and association errors | `exp_coop_robust_eq.py` | `coop_robust_eq/` |
| Fig. 3 | DeepMIMO O1\_28: narrowband and wideband designs on 64 subcarriers | `exp_deepmimo.py` | `deepmimo/` |
| Table II | Centered and uncentered FIM decompositions | `exp_centering.py` | `centering/` |
| Table III | Outer-bound gap and its parts across power and inter-site distance | `exp_tightness.py` | `tightness/` |

Table I compares related studies and involves no computation.

## Other claims

| Claim | Script | Results |
|---|---|---|
| Closed-form FIM equals numerical differentiation of the measurement mean | `validate_fim.py` | printed |
| Separability conditions (S1) to (S3), measured on the 1000 geometries of the main study (the direct-path cancellation of (S3) is assumed, not simulated) | `exp_separability.py` | `separability/` |
| Analytical bound on the optimism of the known-gain FIM, and its tightness | `exp_optimism.py` | `optimism/` |
| Weighted sum against the epsilon-constrained variant (Remark 1) | `exp_epsilon.py`, `eps_constrained.py` | `eps_constrained/` |
| Iterations, run time, and the cost of certifying the proximal parameter | `exp_convergence.py`, `exp_main.py` | `convergence/`, `main/` |
| Certified bound for the nuisance-aware designs | `exp_bound_eq.py` | `bound_eq/` |
| Cooperation with known-gain designs, for comparison | `exp_cooperation.py` | `cooperation/` |
| Practical estimators against the bounds | `exp_estimation.py` | `estimation/` |
| Errors in the predicted target state; expected-FIM design | `exp_robust.py` | `robust/` |
| The same with the designs made and judged under `J_eq`, and at the sensing end | `exp_robust_eq.py` | `robust_eq/` |
| Interference caused by the sensing part of a beam (Proposition 4) | `exp_leakage.py` | `leakage/` |
| Scaling in the number of antennas and of targets | `exp_scaling.py` | `scaling/` |
| Coordinated SDR baseline with an SINR floor, adapted from Babu et al. | `exp_main.py`, `baseline_babu.py` | `main/` |

Scripts are under `sim/`, results under `sim/results/`.

## Notes on three results worth reading the code for

**The bound is certified, not estimated.** A feasible point of a relaxation
gives a *lower* bound on the relaxation's optimum, so comparing it with the
achievable objective certifies nothing. `bounds.py` and `bounds_eq.py` return
`U_cert`, an upper bound on the relaxation's optimum that is valid at any
feasible reference point, so a poor or failed solve weakens the bound but never
invalidates it, and no realization is discarded.

**The known-gain FIM is optimistic, and the code measures by how much.**
`isac_core.py` computes `J`, the receive-angle part `J_rx` and the
nuisance-aware `J_eq` from the same bilinear terms, and Algorithm 1 can be run
against either `J` or `J_eq`. The main study reports both designs, each judged
under both models.

**The DeepMIMO channels are wideband.** `exp_deepmimo.py` evaluates every
design on 64 subcarriers, `H(f) = sum_l h_l exp(-j 2 pi f tau_l)`, and also
designs one frequency-flat precoder for the subcarrier-averaged rate, so the
narrowband tap sum used elsewhere is tested rather than assumed. On these
channels Algorithm 1 needs a median of 570 to 2100 iterations for eta > 0, so
this experiment stops it at its tolerance or at 10000 iterations rather than at
the 300 used elsewhere.

Modules under `sim/` that no table above names (for example `run_mc.py`,
`sdr_tight.py`, `certify_all.py`, and the matplotlib scripts in `sim/plots/`)
implement an earlier iteration of the sensing link budget and produce none of
the numbers in the paper. `run_gpu.py` is an import shim for `isac_core.py`.

## What is not here

- **The DeepMIMO scenario files.** Third-party and separately licensed; fetch
  the `O1_28` scenario from <https://deepmimo.net> and point
  `sim/deepmimo_adapter.py` at it.
- **The cited papers and books.** Copyright of their publishers.

## License

MIT for the code and the result arrays; see `LICENSE`. If you use this, please
cite the paper.

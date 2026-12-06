"""
fig_pareto_deepmimo.py -- Pareto frontier on DeepMIMO O1_28 ray-traced channels.

Loads:  ../results/pareto_frontier_deepmimo.npz
Saves:  ../results/figures/fig_pareto_deepmimo.pdf / .png
"""

import os
import sys

# Reuse the MC-aware main() from fig_pareto.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_pareto import main as _main  # noqa: E402


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, '..', 'results',
                             'pareto_frontier_deepmimo.npz')
    _main(data_path=data_path, fig_name='fig_pareto_deepmimo')


if __name__ == '__main__':
    main()

"""
run_gpu.py -- import shim.

The system model, the FIM and Algorithm 1 are implemented once, in
``isac_core.py``.  The experiment scripts import them from here under their
historical module name (``from sim.run_gpu import ISACSystem``), which this
module preserves.  It runs no experiment and writes no file.
"""
try:  # imported as part of the ``sim`` package
    from .isac_core import (ISACSystem, steering_vector, steering_vector_deriv,  # noqa: F401
                            compute_path_loss_db, device, cdtype, _LOG2E)
except ImportError:  # imported with sim/ on sys.path
    from isac_core import (ISACSystem, steering_vector, steering_vector_deriv,  # noqa: F401
                           compute_path_loss_db, device, cdtype, _LOG2E)

RESULTS_DIR = __import__("os").path.join(
    __import__("os").path.dirname(__import__("os").path.abspath(__file__)), "results")

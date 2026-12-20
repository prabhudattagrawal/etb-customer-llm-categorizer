"""Adapter inspection helpers: run discovery, tensor loading, and plots.

The notebook stays a thin driver; everything numeric lives here so the same code
can run headless:

    python -m visualization

Modules
-------
theme     the project's one chart theme, shared with ETB_LLM_Categoriser.ipynb
runs      run registry, adapter tensors, module table, training history
plots     the five 2D figures and the two 3D views
behaviour base vs fine-tuned generation on held-out records
report    build every figure for one run and save it
comparison charts for ETB_Model_Comparison.ipynb

Submodules load on first access, so importing ``visualization.theme`` does not pull
in the model stack.
"""
import importlib

_SUBMODULES = {"behaviour", "comparison", "plots", "report", "runs", "theme"}

__all__ = sorted(_SUBMODULES)


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f"visualization.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(_SUBMODULES)

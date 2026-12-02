"""OpenCFD-AI: neural-operator surrogates for incompressible flow.

Predictions from this package are AI-generated approximations. They are not validated
CFD results and must not be used for certification or safety-critical design.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("opencfd-ai")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]

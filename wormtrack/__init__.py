"""Wriggle: tracking and behaviour analysis of a single worm in a dish video."""
import os as _os
import sys as _sys

# Before PyTorch is imported anywhere (it is imported only when a network is used):
# operations Apple's MPS lacks run on the CPU instead of failing, and on macOS pip's PyTorch
# may load its own OpenMP library next to another one (conda's, numpy's): without this the
# program stops with "OMP: Error #15 ... libomp.dylib already initialized".
_os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if _sys.platform == 'darwin':
    _os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

from ._version import __version__

__all__ = ["__version__"]

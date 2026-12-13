
# Before PyTorch is imported anywhere: CPU fallback for operations MPS lacks, and on macOS no
# "OMP: Error #15" when pip's PyTorch and another OpenMP library meet (see devcheck.safe_env).
from .devcheck import safe_env as _safe_env
_safe_env()

"""Build and load the hand-written ring all-reduce kernels.

The CUDA source lives in kernels/ring.cu. torch.utils.cpp_extension compiles
it once and caches the shared library under ~/.cache/torch_extensions.
"""

from __future__ import annotations

import os
from pathlib import Path

_KERNELS = Path(__file__).parent / "kernels"


def _ensure_cuda_home() -> None:
    """On Arch, the CUDA toolkit lives in /opt/cuda and is not on PATH."""
    if os.environ.get("CUDA_HOME"):
        return
    for candidate in ("/opt/cuda", "/usr/local/cuda"):
        if (Path(candidate) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = candidate
            return


def load_ring(verbose: bool = False):
    """Compile (once) and return the extension module."""
    _ensure_cuda_home()
    from torch.utils.cpp_extension import load

    return load(
        name="rankscope_ring",
        sources=[str(_KERNELS / "ring.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=verbose,
    )

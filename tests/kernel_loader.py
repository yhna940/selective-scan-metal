"""Pick which build of the kernel the tests (and benchmarks) run against.

SELECTIVE_SCAN_BACKEND:
  dev      (default) JIT-build the Metal ops from this checkout (dev/build_local.py); needs a Mac.
  local    the kernel-builder output in ./build, via kernels.get_local_kernel; needs a Mac.
  hub      kernels.get_kernel($SELECTIVE_SCAN_REPO, version=$SELECTIVE_SCAN_VERSION or 0).
  cpu      run the Metal kernels on the CPU through dev/msl_shim (dev/cpu_ops.py); runs anywhere.
"""

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load():
    mode = os.environ.get("SELECTIVE_SCAN_BACKEND", "dev")
    if mode == "cpu":
        sys.path.insert(0, str(ROOT / "dev"))
        import cpu_ops

        return cpu_ops.load(), torch.device("cpu")
    if mode == "dev":
        sys.path.insert(0, str(ROOT / "dev"))
        import build_local

        return build_local.load(), torch.device("mps")
    import kernels

    if mode == "local":
        return kernels.get_local_kernel(ROOT, trust_remote_code=True), torch.device("mps")
    if mode == "hub":
        repo = os.environ["SELECTIVE_SCAN_REPO"]
        version = int(os.environ.get("SELECTIVE_SCAN_VERSION", "0"))
        return kernels.get_kernel(repo, version=version, trust_remote_code=True), torch.device("mps")
    raise ValueError(f"unknown SELECTIVE_SCAN_BACKEND={mode!r}")


ss, DEVICE = load()

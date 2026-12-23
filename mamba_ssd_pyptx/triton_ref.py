"""Load ``mamba_ssm``'s Triton SSD kernels for parity tests and benchmarks.

``mamba_ssm/__init__.py`` imports its compiled CUDA extensions, which are
not needed here. If ``mamba_ssm`` is not importable, the package is
registered as a namespace stub pointing at a source checkout
(``$MAMBA_SRC`` or ``third_party/mamba``) so that only the pure-Triton
modules under ``mamba_ssm/ops/triton`` are executed.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path


def load():
    """Return the ``mamba_ssm.ops.triton.ssd_combined`` module, or None."""
    try:
        return importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
    except Exception:
        pass
    src = Path(os.environ.get("MAMBA_SRC", Path(__file__).resolve().parent.parent / "third_party" / "mamba"))
    pkg_dir = src / "mamba_ssm"
    if not pkg_dir.is_dir():
        return None
    for name in [m for m in sys.modules if m == "mamba_ssm" or m.startswith("mamba_ssm.")]:
        del sys.modules[name]
    pkg = types.ModuleType("mamba_ssm")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["mamba_ssm"] = pkg
    try:
        return importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
    except Exception as e:  # pragma: no cover - environment dependent
        print(f"[triton_ref] could not import mamba_ssm Triton kernels: {e!r}", file=sys.stderr)
        return None

"""Kernel builders' cache, in memory and on disk.

Every ``build_*`` function specializes its kernel on the shapes (batch, padded length, heads, ...), and pyptx
traces the Python body into PTX on the first call of each specialization: ~10-50 ms per kernel, ~250 ms for a
new shape's forward and backward. Training on bucketed batches meets a new shape almost every step until all of
them have been seen once, and a new process starts from nothing.

:func:`cached_build` keeps the built kernels in memory (as ``functools.cache`` did) and stores each traced PTX
under ``$MAMBA_SSD_CACHE_DIR`` (default ``~/.cache/mamba_ssd``), keyed by the builder, its arguments, the target
arch, the PTX version, pyptx's version and a hash of this package's source. A later process loads the PTX
instead of tracing; the driver then JITs it (and caches the binary in its own compute cache). Set
``MAMBA_SSD_DISK_CACHE=0`` to turn the disk cache off.

pyptx 0.1.1 has no hook for this, so the cache wraps ``Kernel._trace`` (the call from ``Kernel.__call__``
only) and ``emit`` in ``pyptx.kernel``; kernels not built here are untouched.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pyptx

F = TypeVar("F", bound=Callable[..., Any])

_KEY_ATTR = "_mamba_ssd_key"

stats = {"traced": 0, "loaded": 0}
"""How many kernel specializations this process traced and how many it loaded from the disk cache."""


def cache_dir() -> Path | None:
    """The disk cache directory, or None when the disk cache is off."""
    if os.environ.get("MAMBA_SSD_DISK_CACHE", "1").lower() in ("0", "false", "no", "off"):
        return None
    if os.environ.get("MAMBA_SSD_CACHE_DIR"):
        return Path(os.environ["MAMBA_SSD_CACHE_DIR"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mamba_ssd"


@functools.cache
def _source_hash() -> str:
    h = hashlib.sha256(f"pyptx {pyptx.__version__}".encode())
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def cached_build(builder: F) -> F:
    """``functools.cache`` for a kernel builder that also tags the kernel for the disk cache."""

    @functools.cache
    @functools.wraps(builder)
    def build(*args: Any, **kwargs: Any) -> Any:
        k = builder(*args, **kwargs)
        setattr(k, _KEY_ATTR, (builder.__module__, builder.__qualname__, args, tuple(sorted(kwargs.items()))))
        return k

    return build  # pyright: ignore[reportReturnType]


class _Traced:
    """Stands in for the traced IR module: ``emit`` returns its PTX."""

    __slots__ = ("ptx",)

    def __init__(self, ptx: str):
        self.ptx = ptx


def _install() -> None:
    kmod = sys.modules["pyptx.kernel"]
    Kernel = kmod.Kernel
    if getattr(Kernel, "_mamba_ssd_cache", False):
        return
    trace, emit = Kernel._trace, kmod.emit

    def cached_trace(self, _shape_env=None, **kwargs):
        key = getattr(self, _KEY_ATTR, None)
        root = cache_dir()
        if key is None or root is None or _shape_env is None:
            return trace(self, _shape_env, **kwargs)
        digest = hashlib.sha256(repr((
            _source_hash(), key, self._arch, self._version,
            tuple(sorted(_shape_env.items())), tuple(sorted(kwargs.items())),
        )).encode()).hexdigest()[:40]
        kept = self.__dict__.setdefault("_mamba_ssd_traced", {})
        if digest in kept:
            return kept[digest]
        path = root / f"{digest}.json"
        rec = None
        with contextlib.suppress(OSError, ValueError):  # missing or half-written: trace again
            rec = json.loads(path.read_text())
        if rec is not None and rec.get("key") == repr(key):
            module = _Traced(rec["ptx"])
            self._last_trace_smem = rec["smem"]
            stats["loaded"] += 1
        else:
            ir = trace(self, _shape_env, **kwargs)
            stats["traced"] += 1
            module = _Traced(emit(ir))
            tma = getattr(self, "_tma_names_by_module_id", {}).get(id(ir), ())
            if tma:  # kernels with TMA descriptors (none here) are not cached
                return ir
            rec = dict(key=repr(key), smem=getattr(self, "_last_trace_smem", 0), ptx=module.ptx)
            try:
                root.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=root, suffix=".tmp")
                with os.fdopen(fd, "w") as f:
                    json.dump(rec, f)
                os.replace(tmp, path)  # atomic: concurrent processes (DDP ranks) may write the same entry
            except OSError:
                pass
        kept[digest] = module  # keeps id(module) unique for the TMA side table
        self.__dict__.setdefault("_tma_names_by_module_id", {})[id(module)] = ()
        return module

    def cached_emit(module, *args, **kwargs):
        if isinstance(module, _Traced):
            return module.ptx
        return emit(module, *args, **kwargs)

    Kernel._trace = cached_trace  # pyright: ignore[reportAttributeAccessIssue]
    setattr(kmod, "emit", cached_emit)  # noqa: B010  (a module attribute pyright cannot type)
    Kernel._mamba_ssd_cache = True


_install()

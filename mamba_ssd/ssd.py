"""``mamba_chunk_scan_combined`` built from the five pyptx kernels.

Forward:  chunk_cumsum -> chunk_state -> state_passing -> bmm_chunk -> chunk_scan
By default stages 3 and 4 run as one kernel (``chunk_state_passing``;
``fuse_state=False`` runs them separately and also returns the per-chunk
states as an intermediate). With ``fuse_cb=True``, chunk_scan recomputes C @ B^T itself and
bmm_chunk is skipped.

Backward: :func:`mamba_ssd.ssd_bwd.ssd_backward` runs the pyptx
backward kernels (``bwd_*.py``) after recomputing dt, CB and the chunk
states by default. With ``save_intermediates=True``, autograd retains these
values from forward. The full backward saves the pre-gate output when using ``z``.
``backward="reference"`` differentiates the fp32 PyTorch reference instead.
"""
from __future__ import annotations

import math
from typing import Any, Literal, overload

import torch

from ._lib import pack_activation, pad_dt
from .bmm_chunk import build_bmm_chunk
from .chunk_cumsum import build_chunk_cumsum
from .chunk_scan import build_chunk_scan
from .chunk_state import build_chunk_state
from .chunk_state_passing import build_chunk_state_passing
from .state_passing import build_state_passing

SUPPORTED_CHUNK = (64, 128, 256)


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


Tensor = torch.Tensor
Intermediates = dict[str, Any]


@overload
def ssd_forward(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                D: Tensor | None = ..., z: Tensor | None = ..., dt_bias: Tensor | None = ...,
                initial_states: Tensor | None = ..., dt_softplus: bool = ...,
                dt_limit: tuple[float, float] = ..., fuse_cb: bool = ..., fuse_state: bool = ...,
                return_intermediates: Literal[False] = ...) -> tuple[Tensor, Tensor]: ...
@overload
def ssd_forward(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                D: Tensor | None = ..., z: Tensor | None = ..., dt_bias: Tensor | None = ...,
                initial_states: Tensor | None = ..., dt_softplus: bool = ...,
                dt_limit: tuple[float, float] = ..., fuse_cb: bool = ..., fuse_state: bool = ...,
                *, return_intermediates: Literal[True], _save_gate: bool = ..., _pack: bool = ...
                ) -> tuple[Tensor, Tensor, Intermediates]: ...
def ssd_forward(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                D: Tensor | None = None, z: Tensor | None = None, dt_bias: Tensor | None = None,
                initial_states: Tensor | None = None, dt_softplus: bool = False,
                dt_limit: tuple[float, float] = (0.0, float("inf")), fuse_cb: bool = False,
                fuse_state: bool = True, return_intermediates: bool = False, *, _save_gate: bool = True,
                _pack: bool = False
                ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Intermediates]:
    """Run the five-stage SSD forward pass with the pyptx kernels.

    Shapes follow ``mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined``:

    x, z: (batch, seqlen, nheads, headdim) bf16 · dt: (batch, seqlen, nheads)
    A, dt_bias: (nheads,) · B, C: (batch, seqlen, ngroups, dstate) bf16
    D: (nheads,) or (nheads, headdim) · initial_states: (batch, nheads, headdim, dstate)

    Returns ``(out, final_states)``, plus a dict of every intermediate when
    ``return_intermediates`` is set. ``out`` is bf16, ``final_states`` fp32.
    """
    Bz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    Q = int(chunk_size)
    _check(x.is_cuda, "inputs must be CUDA tensors")
    _check(Q in SUPPORTED_CHUNK, f"chunk_size must be one of {SUPPORTED_CHUNK}")
    _check(P % 64 == 0, f"headdim must be a multiple of 64 (got {P})")
    _check(N in (64, 128, 256), f"dstate must be 64, 128 or 256 (got {N})")
    _check(H % G == 0, "nheads must be a multiple of ngroups")
    _check(x.dtype == torch.bfloat16 and B.dtype == torch.bfloat16 and C.dtype == torch.bfloat16,
           "x, B and C must be bfloat16")
    _check(B.shape == C.shape == (Bz, L, G, N), "B and C must be (batch, seqlen, ngroups, dstate)")
    _check(dt.shape == (Bz, L, H) and A.shape == (H,), "bad dt / A shape")
    if z is not None:
        _check(z.shape == x.shape and z.dtype == torch.bfloat16, "z must match x (bf16)")

    NC = math.ceil(L / Q)
    Lp = NC * Q
    pad = Lp - L
    for t in (x, B, C, z):
        if t is not None:
            _check(t.numel() * Lp // L < 2 ** 32, "tensors must have < 2**32 elements")
    _check(Bz * NC * H * P * N < 2 ** 32, "states tensor must have < 2**32 elements")

    xp = pack_activation(x, pad)
    Bp = pack_activation(B, pad)
    Cp = pack_activation(C, pad)
    zp = pack_activation(z, pad) if z is not None else None
    dtp, L_valid = pad_dt(dt, pad, dt_limit[0])
    A32 = A.float().contiguous()

    # 1. dt preprocessing + intra-chunk cumulative decay
    k1 = build_chunk_cumsum(Bz, Lp, H, Q, has_bias=dt_bias is not None, softplus=bool(dt_softplus),
                            dt_min=float(dt_limit[0]), dt_max=float(dt_limit[1]), L_valid=L_valid)
    if dt_bias is not None:
        dt_out, dA_cs = k1(dtp, A32, dt_bias.float().contiguous())
    else:
        dt_out, dA_cs = k1(dtp, A32)

    init = None
    if initial_states is not None:
        _check(initial_states.shape == (Bz, H, P, N), "initial_states must be (b, h, p, n)")
        init = initial_states.float().contiguous()
    if fuse_state:
        # 3.+4. chunk states and their propagation in one pass; per-chunk f32
        # states never reach HBM
        states = None
        k34 = build_chunk_state_passing(Bz, Lp, H, P, G, N, Q, has_init=init is not None)
        prev, final = k34(Bp, xp, dt_out, dA_cs, *([init] if init is not None else []))
    else:
        # 3. chunk end states
        states = build_chunk_state(Bz, Lp, H, P, G, N, Q)(Bp, xp, dt_out, dA_cs)
        # 4. propagate across chunks
        k4 = build_state_passing(Bz, NC, H, P * N, Q, has_init=init is not None)
        flat = states.view(Bz, NC, H, P * N)
        if init is not None:
            prev, final = k4(flat, dA_cs, init.view(Bz, H, P * N))
        else:
            prev, final = k4(flat, dA_cs)
    prev = prev.view(Bz, NC, H, P, N)

    # 5. outputs
    extra = []
    if D is not None:
        Dm = D.float() if D.dim() == 2 else D.float()[:, None].expand(H, P)
        extra.append(Dm.contiguous())
    if zp is not None:
        extra.append(zp)
    store_gate = return_intermediates and _save_gate
    k5 = build_chunk_scan(Bz, Lp, H, P, G, N, Q, has_D=D is not None, has_z=z is not None,
                          fuse_cb=fuse_cb, store_out_x=store_gate)
    if fuse_cb:
        CB = None
        res = k5(Bp, xp, dt_out, dA_cs, Cp, prev, *extra)
    else:
        CB = build_bmm_chunk(Bz, Lp, G, N, Q, causal=not return_intermediates and Q > 64)(Cp, Bp)
        res = k5(CB, xp, dt_out, dA_cs, Cp, prev, *extra)
    out, out_x = (res if (z is not None and store_gate) else (res, None))
    full_gate = out_x
    if pad:
        out = out[:, :L]
        out_x = out_x[:, :L] if out_x is not None else None
    final = final.view(Bz, H, P, N)
    if not return_intermediates:
        return out, final
    im: Intermediates = dict(dt=dt_out, dA_cumsum=dA_cs, CB=CB, chunk_states=states,
                             states=prev, out_x=out_x)
    if _pack:
        im["_packed"] = (xp, Bp, Cp, zp, full_gate)
    return out, final, im


class _SSDFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, z, dt_bias, initial_states, chunk_size, dt_softplus,
                dt_limit, fuse_cb, backward, save_intermediates):
        kw: dict[str, Any] = dict(D=D, z=z, dt_bias=dt_bias, initial_states=initial_states,
                                  dt_softplus=dt_softplus, dt_limit=dt_limit, fuse_cb=fuse_cb)
        if backward != "reference":
            # The kernels handle missing output gradients, including final-only losses.
            ctx.set_materialize_grads(False)
        out_x = None
        needs = ctx.needs_input_grad[:9]
        # With fixed coefficients, dx depends on the reverse states only.
        x_path = needs[0] and not any(needs[1:6]) and not any(needs[7:])
        save_gate = z is not None and (not x_path or needs[6])
        packed = (None, None, None, None)
        cache: tuple[Any, ...] = (None, None, None, None)
        if (save_gate or save_intermediates) and backward != "reference" and any(needs):
            out, final, im = ssd_forward(x, dt, A, B, C, chunk_size, **kw, return_intermediates=True,
                                        _save_gate=save_gate, _pack=save_intermediates)
            out_x = im["out_x"]
            if save_intermediates:
                cache = (im["dt"], im["dA_cumsum"], im["CB"], None if x_path else im["states"])
                if x.shape[1] % int(chunk_size) or any(t is not None and not t.is_contiguous()
                                                      for t in (x, B, C, z)):
                    xp, Bp, Cp, zp, out_x = im["_packed"]
                    packed = (None if x_path else xp, Bp, Cp, zp)
        else:
            out, final = ssd_forward(x, dt, A, B, C, chunk_size, **kw)
        ctx.save_for_backward(x, dt, A, B, C, D, z, dt_bias, initial_states, out_x, *cache, *packed)
        ctx.cfg = (chunk_size, dt_softplus, dt_limit, backward, x_path)
        return out, final

    @staticmethod
    def backward(ctx, dout, dfinal):  # pyright: ignore[reportIncompatibleMethodOverride]
        *saved, out_x, dt_out, dA_cs, CB, prev, xp, Bp, Cp, zp = ctx.saved_tensors
        chunk_size, dt_softplus, dt_limit, backward, x_path = ctx.cfg
        names = ("x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_states")
        if backward != "reference":
            from .ssd_bwd import ssd_backward
            x, dt, A, B, C, D, z, dt_bias, init = saved
            g = ssd_backward(dout, dfinal, x, dt, A, B, C, chunk_size, D=D, z=z, dt_bias=dt_bias,
                             initial_states=init, out_x=out_x, dt_softplus=dt_softplus,
                             dt_limit=dt_limit, _x_path=x_path, _compensate=backward == "compensated",
                             _packed=None if Bp is None else (xp, Bp, Cp, zp),
                             _saved=None if dt_out is None else (dt_out, dA_cs, CB, prev))
            res = [g[n] if ctx.needs_input_grad[i] else None for i, n in enumerate(names)]
            return (*res, None, None, None, None, None, None)
        # backward == "reference": autograd through the fp32 PyTorch reference
        from .reference import ssd_ref
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_(t.requires_grad) if t is not None else None
                      for t in saved]
            x, dt, A, B, C, D, z, dt_bias, init = leaves
            out, final = ssd_ref(x, dt, A, B, C, chunk_size, D=D, z=z, dt_bias=dt_bias,
                                 initial_states=init, dt_softplus=dt_softplus, dt_limit=dt_limit)
            pairs = [(out, dout)]
            if dfinal is not None:
                pairs.append((final, dfinal))
            want = [t for t in leaves if t is not None and t.requires_grad]
            grads = torch.autograd.grad([o for o, _ in pairs], want,
                                        [g.to(o.dtype) for o, g in pairs], allow_unused=True)
        it = iter(grads)
        res = [next(it) if (t is not None and t.requires_grad) else None for t in leaves]
        res = [g.to(t.dtype) if g is not None else None for g, t in zip(res, saved, strict=True)]
        return (*res, None, None, None, None, None, None)


@overload
def mamba_chunk_scan_combined(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                              D: Tensor | None = ..., z: Tensor | None = ..., dt_bias: Tensor | None = ...,
                              initial_states: Tensor | None = ..., dt_softplus: bool = ...,
                              dt_limit: tuple[float, float] = ..., return_final_states: Literal[False] = ...,
                              fuse_cb: bool = ..., backward: str = ...,
                              save_intermediates: bool = ...) -> Tensor: ...
@overload
def mamba_chunk_scan_combined(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                              D: Tensor | None = ..., z: Tensor | None = ..., dt_bias: Tensor | None = ...,
                              initial_states: Tensor | None = ..., dt_softplus: bool = ...,
                              dt_limit: tuple[float, float] = ..., *, return_final_states: Literal[True],
                              fuse_cb: bool = ..., backward: str = ...,
                              save_intermediates: bool = ...) -> tuple[Tensor, Tensor]: ...
def mamba_chunk_scan_combined(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int,
                              D: Tensor | None = None, z: Tensor | None = None, dt_bias: Tensor | None = None,
                              initial_states: Tensor | None = None, dt_softplus: bool = False,
                              dt_limit: tuple[float, float] = (0.0, float("inf")),
                              return_final_states: bool = False, fuse_cb: bool = False,
                              backward: str = "pyptx",
                              save_intermediates: bool = False) -> Tensor | tuple[Tensor, Tensor]:
    """Drop-in for ``mamba_ssm``'s function of the same name (no seq_idx / cu_seqlens).

    ``backward="pyptx"`` (default) runs the pyptx backward kernels;
    backward="compensated" adds the gate rounding residual to the dCB product.
    ``save_intermediates=True`` retains dt, prefix sums, incoming states and
    unfused CB for pyptx backward, including any padded or contiguous
    activation copies. This trades activation memory for speed. With only
    x (and optionally z) requiring gradients, no incoming states are saved.
    ``backward="reference"`` differentiates the fp32 PyTorch reference instead.
    """
    if backward not in ("pyptx", "compensated", "reference"):
        raise ValueError("backward must be 'pyptx', 'compensated' or 'reference'")
    result = _SSDFunction.apply(x, dt, A, B, C, D, z, dt_bias, initial_states, chunk_size,
                                dt_softplus, tuple(dt_limit), fuse_cb, backward,
                                save_intermediates and torch.is_grad_enabled())
    assert result is not None
    out, final = result
    return (out, final) if return_final_states else out

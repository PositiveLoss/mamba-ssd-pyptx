"""SSD backward pass assembled from the pyptx backward kernels.

Reuse saved tensors or recompute (forward kernels): dt / dA_cumsum, CB = C @ B^T, the states entering
each chunk. Then:

    dy, dz       bwd_elementwise.build_dy_bwd        (only with z; otherwise dy = dout)
    Gn, dinit    bwd_state_passing                   reverse state recurrence (+ ddA[last])
    dCB          bwd_dcb                             diagonal blocks (+ ddA, ddt, dD)
    dx           bwd_dx
    dC, dB       bwd_dbc                             (+ ddA, ddt)
    ddt, dA, dbias   bwd_elementwise.build_dt_bwd    reverse cumsum + dt chain

See :mod:`mamba_ssd.reference_bwd` for the math.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ._lib import ensure_cuda_context, pad_dt
from .bmm_chunk import build_bmm_chunk
from .bwd_dbc import build_dbc_bwd
from .bwd_dcb import build_dcb_bwd
from .bwd_dx import build_dx_bwd
from .bwd_elementwise import build_dt_bwd, build_dy_bwd
from .bwd_state_passing import build_state_passing_bwd
from .chunk_cumsum import build_chunk_cumsum
from .chunk_state_passing import build_chunk_state_passing

_SMS = None


def _num_sms():
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _SMS


def ssd_backward(dout, dfinal, x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None,
                 initial_states=None, out_x=None, dt_softplus=False,
                 dt_limit=(0.0, float("inf")), *, _saved=None):
    """Gradients of ``ssd_forward``'s (out, final_states).

    ``out_x`` is the pre-gate output (required when ``z`` is given). Returns a
    dict with keys x, dt, A, B, C, D, z, dt_bias, initial_states (None for
    absent inputs), in the dtypes of the inputs.
    """
    Bz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    Q = int(chunk_size)
    NC = math.ceil(L / Q)
    Lp = NC * Q
    pad = Lp - L
    dev = x.device
    ensure_cuda_context(dev.index if dev.index is not None else torch.cuda.current_device())

    def prep(t, dtype):
        t = t.to(dtype)
        if pad:
            t = F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad))
        return t.contiguous()

    xp, Bp, Cp = prep(x, torch.bfloat16), prep(B, torch.bfloat16), prep(C, torch.bfloat16)
    dtp, L_valid = pad_dt(dt, pad, dt_limit[0])
    A32 = A.float().contiguous()
    if dout is None:
        dout = torch.zeros(Bz, L, H, P, device=dev, dtype=torch.bfloat16)
    doutp = prep(dout, torch.bfloat16)
    bias = dt_bias.float().contiguous() if dt_bias is not None else None

    if _saved is None:
        k1 = build_chunk_cumsum(Bz, Lp, H, Q, has_bias=bias is not None, softplus=bool(dt_softplus),
                                dt_min=float(dt_limit[0]), dt_max=float(dt_limit[1]), L_valid=L_valid)
        dt_out, dA_cs = k1(dtp, A32, *([bias] if bias is not None else []))
        init = initial_states.float().contiguous() if initial_states is not None else None
        prev, _ = build_chunk_state_passing(Bz, Lp, H, P, G, N, Q, has_init=init is not None)(
            Bp, xp, dt_out, dA_cs, *([init] if init is not None else []))
        CB = None
    else:
        dt_out, dA_cs, CB, prev = _saved
    if CB is None:  # no cache, or forward fused CB into chunk_scan
        CB = build_bmm_chunk(Bz, Lp, G, N, Q, causal=Q > 64)(Cp, Bp)

    ddA = torch.zeros(Bz, H, NC, Q, device=dev)
    ddt = torch.zeros_like(ddA)

    # ---- dy, dz, dD ----
    dz = dD = None
    dy = doutp
    if D is not None:
        dD = torch.zeros(H, P, device=dev)
    if z is not None:
        # (dD is accumulated by the dCB kernel, which has dy and x tiles in SMEM anyway)
        assert out_x is not None, "out_x is required for the z gradient"
        R = next(r for r in (32, 16, 8, 4) if (Bz * Lp) % r == 0)
        k = build_dy_bwd(Bz, Lp, H, P, has_z=True, has_D=False, rows_per_cta=R)
        dy, dz = k(doutp, prep(z, torch.bfloat16), prep(out_x, torch.bfloat16))

    # ---- reverse state recurrence ----
    kspb = build_state_passing_bwd(Bz, Lp, H, P, G, N, Q, has_dfinal=dfinal is not None)
    Gn, dinit = kspb(Cp, dy, dA_cs, prev, *([dfinal.float().contiguous()] if dfinal is not None else []),
                     ddA)

    # ---- diagonal blocks ----
    T = Q // 64
    tiles = Bz * NC * G * T * (T + 1) // 2
    HPG = H // G
    HS = next((d for d in range(1, HPG + 1) if HPG % d == 0 and tiles * d >= 4 * _num_sms()), HPG)
    dCB = torch.zeros(Bz, NC, G, Q, Q, device=dev)
    build_dcb_bwd(Bz, Lp, H, P, G, Q, HS=HS, has_dD=dD is not None)(
        dy, xp, dt_out, dA_cs, CB, dCB, ddA, ddt, *([dD] if dD is not None else []))

    # ---- dx, dC, dB ----
    Dm = None
    if D is not None:
        Dm = (D.float() if D.dim() == 2 else D.float()[:, None].expand(H, P)).contiguous()
    dx = build_dx_bwd(Bz, Lp, H, P, G, N, Q, has_D=Dm is not None)(
        dy, Bp, Gn, CB, dt_out, dA_cs, *([Dm] if Dm is not None else []))
    dC = build_dbc_bwd(Bz, Lp, H, P, G, N, Q, mode="C")(dy, prev, Cp, Bp, dCB, dt_out, dA_cs, ddA)
    dB = build_dbc_bwd(Bz, Lp, H, P, G, N, Q, mode="B")(xp, Gn, Bp, Cp, dCB, dt_out, dA_cs, ddA, ddt)

    # ---- dt chain ----
    dA = torch.zeros(H, device=dev)
    dbias = torch.zeros(H, device=dev) if bias is not None else None
    kdt = build_dt_bwd(Bz, Lp, H, Q, has_bias=bias is not None, softplus=bool(dt_softplus),
                       dt_min=float(dt_limit[0]), dt_max=float(dt_limit[1]), L_valid=L_valid)
    ddt_raw = kdt(ddA, ddt, dt_out, dtp, A32, *([bias] if bias is not None else []), dA,
                  *([dbias] if dbias is not None else []))

    grads: dict[str, torch.Tensor | None] = dict(
        x=dx[:, :L].to(x.dtype), dt=ddt_raw[:, :L].to(dt.dtype), A=dA.to(A.dtype),
        B=dB[:, :L].to(B.dtype), C=dC[:, :L].to(C.dtype),
        D=None, z=None, dt_bias=None, initial_states=None,
    )
    if D is not None and dD is not None:
        grads["D"] = (dD.sum(-1) if D.dim() == 1 else dD).to(D.dtype)
    if z is not None and dz is not None:
        grads["z"] = dz[:, :L].to(z.dtype)
    if dt_bias is not None and dbias is not None:
        grads["dt_bias"] = dbias.to(dt_bias.dtype)
    if initial_states is not None:
        grads["initial_states"] = dinit.to(initial_states.dtype)
    return grads

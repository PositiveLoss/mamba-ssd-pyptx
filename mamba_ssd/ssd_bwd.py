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

from ._lib import ensure_cuda_context, pack_activation, pad_dt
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
                 dt_limit=(0.0, float("inf")), *, _saved=None, _x_path=False, _packed=None, _compensate=False):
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

    if _packed is None:
        xp = None if _x_path else pack_activation(x, pad)
        Bp, Cp = pack_activation(B, pad), pack_activation(C, pad)
        zp = pack_activation(z, pad) if z is not None else None
        if out_x is not None:
            out_x = pack_activation(out_x, pad)
    else:
        xp, Bp, Cp, zp = _packed
    dtp, L_valid = pad_dt(dt, pad, dt_limit[0])
    A32 = A.float().contiguous()
    if dout is None:
        dout = torch.zeros(Bz, L, H, P, device=dev, dtype=torch.bfloat16)
    doutp = pack_activation(dout, pad)
    bias = dt_bias.float().contiguous() if dt_bias is not None else None

    if _saved is None:
        k1 = build_chunk_cumsum(Bz, Lp, H, Q, has_bias=bias is not None, softplus=bool(dt_softplus),
                                dt_min=float(dt_limit[0]), dt_max=float(dt_limit[1]), L_valid=L_valid)
        dt_out, dA_cs = k1(dtp, A32, *([bias] if bias is not None else []))
        prev = None
        if not _x_path:
            init = initial_states.float().contiguous() if initial_states is not None else None
            prev, _ = build_chunk_state_passing(Bz, Lp, H, P, G, N, Q, has_init=init is not None)(
                Bp, xp, dt_out, dA_cs, *([init] if init is not None else []))
        CB = None
    else:
        dt_out, dA_cs, CB, prev = _saved
    if CB is None:  # no cache, or forward fused CB into chunk_scan
        CB = build_bmm_chunk(Bz, Lp, G, N, Q, causal=Q > 64)(Cp, Bp)

    # For frozen coefficients no dCB, dB, dC, dt chain or incoming states are needed.
    residual = _compensate and zp is not None and not _x_path
    err = None
    dz = None
    dy = doutp
    if zp is not None:
        R = next(r for r in (32, 16, 8, 4) if (Bz * Lp) % r == 0)
        dy_only = _x_path and out_x is None
        k = build_dy_bwd(Bz, Lp, H, P, has_z=True, has_D=False, rows_per_cta=R, dy_only=dy_only,
                         residual=residual)
        if dy_only:
            dy = k(doutp, zp)
        else:
            assert out_x is not None, "out_x is required for the z gradient"
            gate = k(doutp, zp, out_x)
            if residual:
                dy, dz, err = gate
            else:
                dy, dz = gate

    Dm = None
    if D is not None:
        Dm = (D.float() if D.dim() == 2 else D.float()[:, None].expand(H, P)).contiguous()

    def grad_x(states):
        return build_dx_bwd(Bz, Lp, H, P, G, N, Q, has_D=Dm is not None)(
            dy, Bp, states, CB, dt_out, dA_cs, *([Dm] if Dm is not None else []))

    finals = [dfinal.float().contiguous()] if dfinal is not None else []
    store_dinit = not _x_path and initial_states is not None
    kspb = build_state_passing_bwd(Bz, Lp, H, P, G, N, Q, has_dfinal=dfinal is not None,
                                  state_only=_x_path, store_dinit=store_dinit)
    if _x_path:
        Gn = kspb(Cp, dy, dA_cs, *finals)
        return dict(x=grad_x(Gn)[:, :L], z=None if dz is None else dz[:, :L])

    ddA = torch.zeros(Bz, H, NC, Q, device=dev)
    ddt = torch.zeros_like(ddA)
    scalar_D = D is not None and D.dim() == 1
    dD = None if D is None else torch.zeros(H if scalar_D else (H, P), device=dev)
    state_result = kspb(Cp, dy, dA_cs, prev, *finals, ddA)
    Gn, dinit = state_result if store_dinit else (state_result, None)

    # ---- diagonal blocks ----
    T = Q // 64
    tiles = Bz * NC * G * T * (T + 1) // 2
    HPG = H // G
    HS = next((d for d in range(1, HPG + 1) if HPG % d == 0 and tiles * d >= 4 * _num_sms()), HPG)
    dCB = torch.zeros(Bz, NC, G, Q, Q, device=dev)
    build_dcb_bwd(Bz, Lp, H, P, G, Q, HS=HS, has_dD=dD is not None, scalar_D=scalar_D, residual=residual)(
        dy, xp, dt_out, dA_cs, CB, dCB, ddA, ddt, *([dD] if dD is not None else []),
        *([err] if err is not None else []))

    # ---- dx, dC, dB ----
    dx = grad_x(Gn)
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
        grads["D"] = dD.to(D.dtype)
    if z is not None and dz is not None:
        grads["z"] = dz[:, :L].to(z.dtype)
    if dt_bias is not None and dbias is not None:
        grads["dt_bias"] = dbias.to(dt_bias.dtype)
    if initial_states is not None and dinit is not None:
        grads["initial_states"] = dinit.to(initial_states.dtype)
    return grads

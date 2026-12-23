"""Stage-wise PyTorch reference of the SSD backward pass.

The backward kernels split the gradient into the pieces below; this module
computes the same pieces in fp32 so each kernel can be tested on its own,
and the composition is checked against autograd through
:func:`mamba_ssd_pyptx.reference.ssd_ref`.

Per (batch b, chunk c, head h), with a = dA_cumsum, a_last = a[Q-1],
s = state entering the chunk, G = dL/d(state leaving the chunk):

    y        = M @ x + exp(a) * (C @ s^T) + D * x,  M[i,j] = CB[i,j] exp(a_i - a_j) dt_j  (j <= i)
    s_next   = exp(a_last) s + sum_t e_t dt_t x_t (x) B_t,   e_t = exp(a_last - a_t)

    dy            = dout * silu(z);   dz = dout * y * silu'(z);   dD = sum dy * x
    G_c           = sum_i exp(a_i) dy_i (x) C_i + exp(a_last) G_{c+1}          (reverse scan)
    ddA[last]    += exp(a_last) <G_{c+1}, s_c>
    dM[i,j]       = dy_i . x_j  (j <= i);  R = dM * M
    dCB          += dM * exp(a_i - a_j) dt_j        (summed over the heads of a group)
    ddA[i] += rowsum R;  ddA[j] -= colsum R;  ddt[j] += colsum(dM * CB * exp(a_i - a_j))
    dC[i,n]       = sum_h exp(a_i) (dy_i @ s)[n] + (dCB @ B)[i,n];   ddA[i] += exp(a_i) C_i . (dy_i @ s)
    acc[t,n]      = x_t @ G_{c+1};   v_t = B_t . acc_t
    dB[t,n]       = sum_h e_t dt_t acc[t,n] + (dCB^T @ C)[t,n]
    ddt[t] += e_t v_t;   ddA[t] -= e_t dt_t v_t;   ddA[last] += sum_t e_t dt_t v_t
    dx[j,p]       = sum_{i>=j} M[i,j] dy[i,p] + e_j dt_j (B_j @ G_{c+1}^T)[p] + D_p dy[j,p]

and finally a = cumsum(dt * A) gives  d(dtA) = reverse-cumsum(ddA) within each chunk,
ddt += A d(dtA),  dA = sum dt d(dtA),  then the chain through clamp / softplus / bias.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from .reference import _expand_groups


def silu_bwd_parts(z):
    s = torch.sigmoid(z)
    return z * s, s * (1 + z * (1 - s))


def dy_dz_ref(dout, y, z):
    """-> dy, dz (fp32). y is the pre-gate output (out_x)."""
    if z is None:
        return dout.float(), None
    sz, dsz = silu_bwd_parts(z.float())
    return dout.float() * sz, dout.float() * y.float() * dsz


def state_passing_bwd_ref(dy, C, dA_cs, prev, dfinal=None):
    """-> Gn (b, c, h, p, n): dL/d(state leaving chunk c); dinit; ddA_last (b, h, c)."""
    Bz, L, H, P = dy.shape
    NC, Q = dA_cs.shape[2], dA_cs.shape[3]
    Ch = rearrange(_expand_groups(C.float(), H), "b (c l) h n -> b h c l n", l=Q)
    dyc = rearrange(dy.float(), "b (c l) h p -> b h c l p", l=Q)
    dsy = torch.einsum("bhclp,bhcln->bchpn", dyc * torch.exp(dA_cs)[..., None], Ch)
    G = dfinal.float().clone() if dfinal is not None else torch.zeros_like(dsy[:, 0])
    Gn = torch.empty_like(dsy)
    ddA_last = torch.zeros(Bz, H, NC, device=dy.device)
    for c in reversed(range(NC)):
        Gn[:, c] = G
        el = torch.exp(dA_cs[:, :, c, -1])
        ddA_last[:, :, c] = el * (G * prev[:, c].float()).sum((-1, -2))
        G = el[..., None, None] * G + dsy[:, c]
    return Gn, G, ddA_last


def dcb_ref(dy, x, dt_out, dA_cs, CB):
    """-> dCB (b, c, g, Q, Q), ddA (b, h, c, Q), ddt (b, h, c, Q): the diagonal-block terms."""
    Bz, L, H, P = x.shape
    _, NC, G, Q, _ = CB.shape
    dyc = rearrange(dy.float(), "b (c l) h p -> b c h l p", l=Q)
    xc = rearrange(x.float(), "b (c l) h p -> b c h l p", l=Q)
    dM = torch.einsum("bchip,bchjp->bchij", dyc, xc)
    causal = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool))
    a = rearrange(dA_cs, "b h c l -> b c h l")
    d = rearrange(dt_out, "b h c l -> b c h l")
    E = torch.exp((a[..., :, None] - a[..., None, :]).clamp(max=0)) * causal
    CBh = repeat(CB, "b c g i j -> b c (g r) i j", r=H // G)
    dME = dM * E
    R = dME * CBh * d[..., None, :]
    dCB = (dME * d[..., None, :]).view(Bz, NC, G, H // G, Q, Q).sum(3)
    ddA = R.sum(-1) - R.sum(-2)
    ddt = (dME * CBh).sum(-2)
    return dCB, rearrange(ddA, "b c h l -> b h c l"), rearrange(ddt, "b c h l -> b h c l")


def dC_ref(dy, dA_cs, prev, C, dCB, B):
    """-> dC (b, l, g, n) fp32, ddA (b, h, c, Q) from the inter-chunk term."""
    Bz, L, H, P = dy.shape
    G, N = C.shape[2], C.shape[3]
    Q = dA_cs.shape[-1]
    dyc = rearrange(dy.float(), "b (c l) h p -> b c h l p", l=Q)
    acc = torch.einsum("bchlp,bchpn->bchln", dyc, prev.float())            # per head
    ea = torch.exp(rearrange(dA_cs, "b h c l -> b c h l"))[..., None]
    Cc = rearrange(_expand_groups(C.float(), H), "b (c l) h n -> b c h l n", l=Q)
    ddA = (ea * acc * Cc).sum(-1)
    off = (ea * acc).view(Bz, -1, G, H // G, Q, N).sum(3)
    Bc = rearrange(B.float(), "b (c l) g n -> b c g l n", l=Q)
    diag = torch.einsum("bcgij,bcgjn->bcgin", dCB, Bc)
    return rearrange(off + diag, "b c g l n -> b (c l) g n"), rearrange(ddA, "b c h l -> b h c l")


def dB_ref(x, dt_out, dA_cs, Gn, B, dCB, C):
    """-> dB (b, l, g, n) fp32, ddA (b, h, c, Q), ddt (b, h, c, Q) from the chunk-state term."""
    Bz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    Q = dA_cs.shape[-1]
    xc = rearrange(x.float(), "b (c l) h p -> b c h l p", l=Q)
    acc = torch.einsum("bchlp,bchpn->bchln", xc, Gn.float())
    Bh = rearrange(_expand_groups(B.float(), H), "b (c l) h n -> b c h l n", l=Q)
    v = (acc * Bh).sum(-1)                                                  # (b, c, h, l)
    a = rearrange(dA_cs, "b h c l -> b c h l")
    d = rearrange(dt_out, "b h c l -> b c h l")
    e = torch.exp((a[..., -1:] - a).clamp(max=0))
    st = ((e * d)[..., None] * acc).view(Bz, -1, G, H // G, Q, N).sum(3)
    Cc = rearrange(C.float(), "b (c l) g n -> b c g l n", l=Q)
    diag = torch.einsum("bcgij,bcgin->bcgjn", dCB, Cc)
    ddt = e * v
    ddA = -e * d * v
    ddA[..., -1] += (e * d * v).sum(-1)
    dB = rearrange(st + diag, "b c g l n -> b (c l) g n")
    return dB, rearrange(ddA, "b c h l -> b h c l"), rearrange(ddt, "b c h l -> b h c l")


def dx_ref(dy, x, dt_out, dA_cs, CB, B, Gn, D=None):
    """-> dx (b, l, h, p) fp32."""
    Bz, L, H, P = x.shape
    _, NC, G, Q, _ = CB.shape
    a = rearrange(dA_cs, "b h c l -> b c h l")
    d = rearrange(dt_out, "b h c l -> b c h l")
    causal = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool))
    E = torch.exp((a[..., :, None] - a[..., None, :]).clamp(max=0)) * causal
    M = repeat(CB, "b c g i j -> b c (g r) i j", r=H // G) * E * d[..., None, :]
    dyc = rearrange(dy.float(), "b (c l) h p -> b c h l p", l=Q)
    dx = torch.einsum("bchij,bchip->bchjp", M, dyc)
    Bh = rearrange(_expand_groups(B.float(), H), "b (c l) h n -> b c h l n", l=Q)
    e = torch.exp((a[..., -1:] - a).clamp(max=0))
    dx = dx + (e * d)[..., None] * torch.einsum("bchln,bchpn->bchlp", Bh, Gn.float())
    dx = rearrange(dx, "b c h l p -> b (c l) h p")
    if D is not None:
        dx = dx + dy.float() * (D.float() if D.dim() == 2 else D.float()[:, None])
    return dx


def dt_bwd_ref(ddA, ddt, dt, A, dt_out, Q, dt_bias=None, dt_softplus=False,
               dt_limit=(0.0, float("inf"))):
    """ddA, ddt (b, h, c, Q) -> d(dt raw) (b, L, h), dA (h,), d(dt_bias) (h,)."""
    Bz, L, H = dt.shape
    dA_dt = ddA.flip(-1).cumsum(-1).flip(-1)                                # d(dt*A)
    ddt_tot = ddt + A.float()[None, :, None, None] * dA_dt
    dA = (dt_out * dA_dt).sum((0, 2, 3))
    ddt_tot = rearrange(ddt_tot, "b h c l -> b (c l) h")[:, :L]
    v = dt.float() + (dt_bias.float() if dt_bias is not None else 0)
    sp = F.softplus(v) if dt_softplus else v
    g = ddt_tot * ((sp >= dt_limit[0]) & (sp <= dt_limit[1]))
    if dt_softplus:
        g = g * torch.sigmoid(v)
    dbias = g.sum((0, 1)) if dt_bias is not None else None
    return g, dA, dbias


def ssd_bwd_ref(dout, dfinal, x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None,
                initial_states=None, dt_softplus=False, dt_limit=(0.0, float("inf"))):
    """Full backward assembled from the stage references (fp32, no rounding)."""
    from .reference import (
        bmm_chunk_stage_ref,
        chunk_cumsum_stage_ref,
        chunk_scan_stage_ref,
        chunk_state_stage_ref,
        state_passing_stage_ref,
    )
    Bz, L, H, P = x.shape
    Q = chunk_size
    Lp = -(-L // Q) * Q
    pad = Lp - L

    def padL(t):
        return F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) if pad else t

    xp, Bp, Cp = padL(x.float()), padL(B.float()), padL(C.float())
    dtr = padL(dt.float())
    d, a = chunk_cumsum_stage_ref(dtr, A, Q, dt_bias, dt_softplus, dt_limit)
    if pad:
        valid = (torch.arange(Lp, device=x.device) < L).view(-1, Q)
        d = d * valid
        a = torch.cumsum(d * A.float()[None, :, None, None], dim=-1)
    CB = bmm_chunk_stage_ref(Cp, Bp, Q)
    prev, _ = state_passing_stage_ref(chunk_state_stage_ref(Bp, xp, d, a), a, initial_states)
    zp = padL(z.float()) if z is not None else None
    _, y = chunk_scan_stage_ref(CB, xp, d, a, Cp, prev, D=D, z=zp)
    if zp is None:
        y = None
    dy, dz = dy_dz_ref(padL(dout.float()), y, zp)
    dD = None
    if D is not None:
        dD = (dy * xp).sum((0, 1))
        dD = dD if D.dim() == 2 else dD.sum(-1)
    Gn, dinit, ddA_last = state_passing_bwd_ref(dy, Cp, a, prev, dfinal)
    dCB, ddA1, ddt1 = dcb_ref(dy, xp, d, a, CB)
    dC, ddA2 = dC_ref(dy, a, prev, Cp, dCB, Bp)
    dB, ddA3, ddt3 = dB_ref(xp, d, a, Gn, Bp, dCB, Cp)
    dx = dx_ref(dy, xp, d, a, CB, Bp, Gn, D)
    ddA = ddA1 + ddA2 + ddA3
    ddA[..., -1] += ddA_last
    ddt_raw, dA, dbias = dt_bwd_ref(ddA, ddt1 + ddt3, dt, A, d, Q, dt_bias, dt_softplus, dt_limit)
    return dict(x=dx[:, :L], dt=ddt_raw, A=dA, B=dB[:, :L], C=dC[:, :L], D=dD,
                z=dz[:, :L] if dz is not None else None, dt_bias=dbias,
                initial_states=dinit if initial_states is not None else None)

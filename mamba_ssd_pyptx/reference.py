"""Pure-PyTorch references (fp32) for the SSD forward pass and its stages.

* :func:`ssd_sequential_ref` — the plain recurrence, one time step at a
  time. Slow, but independent of any chunking: it is the ground truth.
* :func:`ssd_minimal_discrete` — the ~30-line chunked SSD from the
  Mamba-2 paper / blog ("State Space Duality (Mamba-2) Part III").
* :func:`ssd_ref` — the full ``mamba_chunk_scan_combined`` semantics
  (dt_bias, softplus, dt_limit, D, z, initial states, padding to a whole
  number of chunks) built on :func:`ssd_minimal_discrete`. Differentiable,
  so it also provides the backward pass for :mod:`mamba_ssd_pyptx.ssd`.
* ``*_stage_ref`` — one reference per stage, with exactly the inputs and
  outputs of the corresponding kernel, for unit tests.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat


# ---------------------------------------------------------------------------
# dt preprocessing, shared by every reference
# ---------------------------------------------------------------------------

def process_dt(dt, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf"))):
    """dt + bias -> softplus? -> clamp, in fp32 (what chunk_cumsum_fwd computes)."""
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    return dt.clamp(min=dt_limit[0], max=dt_limit[1])


def _expand_groups(t, nheads):
    return repeat(t, "b l g n -> b l (g r) n", r=nheads // t.shape[2])


def _epilogue(y, x, D, z):
    if D is not None:
        Dv = D.float() if D.dim() == 2 else rearrange(D.float(), "h -> h 1")
        y = y + x.float() * Dv
    if z is not None:
        y = y * F.silu(z.float())
    return y


# ---------------------------------------------------------------------------
# Ground truth: sequential scan
# ---------------------------------------------------------------------------

def ssd_sequential_ref(x, dt, A, B, C, D=None, z=None, dt_bias=None, initial_states=None,
                       dt_softplus=False, dt_limit=(0.0, float("inf"))):
    """h_t = exp(dt_t A) h_{t-1} + dt_t x_t B_t^T ;  y_t = h_t C_t  (fp32)."""
    Bz, L, H, P = x.shape
    dt = process_dt(dt, dt_bias, dt_softplus, dt_limit)                 # (b, l, h)
    Bh = _expand_groups(B.float(), H)
    Ch = _expand_groups(C.float(), H)
    xf = x.float()
    h = (initial_states.float().clone() if initial_states is not None
         else x.new_zeros(Bz, H, P, B.shape[-1], dtype=torch.float32))
    ys = []
    for t in range(L):
        dA = torch.exp(dt[:, t] * A.float())                           # (b, h)
        h = h * dA[:, :, None, None] + torch.einsum("bh,bhp,bhn->bhpn", dt[:, t], xf[:, t], Bh[:, t])
        ys.append(torch.einsum("bhpn,bhn->bhp", h, Ch[:, t]))
    y = torch.stack(ys, dim=1)
    return _epilogue(y, x, D, z), h


# ---------------------------------------------------------------------------
# ssd_minimal_discrete (Mamba-2 paper, listing 1)
# ---------------------------------------------------------------------------

def segsum(x):
    """Stable segment sum: out[..., i, j] = sum_{j < k <= i} x[..., k], -inf above the diagonal."""
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd_minimal_discrete(X, A, B, C, block_len, initial_states=None):
    """
    X: (batch, length, n_heads, d_head)      already multiplied by dt
    A: (batch, length, n_heads)              already multiplied by dt
    B: (batch, length, n_heads, d_state)
    C: (batch, length, n_heads, d_state)
    initial_states: (batch, n_heads, d_head, d_state) or None
    """
    assert X.shape[1] % block_len == 0
    X, A, B, C = [rearrange(t, "b (c l) ... -> b c l ...", l=block_len) for t in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. intra-chunk (diagonal blocks)
    Lmat = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)
    # 2. state of each chunk
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    # 3. inter-chunk recurrence
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    else:
        initial_states = initial_states[:, None]
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]
    # 4. state -> output
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)
    return rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p"), final_state


def ssd_ref(x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None, initial_states=None,
            dt_softplus=False, dt_limit=(0.0, float("inf"))):
    """``mamba_chunk_scan_combined`` semantics in fp32 (differentiable).

    Returns ``(out, final_states)``; ``out`` is fp32.
    """
    Bz, L, H, P = x.shape
    dtp = process_dt(dt, dt_bias, dt_softplus, dt_limit)
    Lp = math.ceil(L / chunk_size) * chunk_size
    pad = Lp - L
    xf, Bf, Cf = x.float(), _expand_groups(B.float(), H), _expand_groups(C.float(), H)
    if pad:
        xf = F.pad(xf, (0, 0, 0, 0, 0, pad))
        Bf = F.pad(Bf, (0, 0, 0, 0, 0, pad))
        Cf = F.pad(Cf, (0, 0, 0, 0, 0, pad))
        dtp = F.pad(dtp, (0, 0, 0, pad))
    y, final = ssd_minimal_discrete(xf * dtp[..., None], A.float() * dtp, Bf, Cf, chunk_size,
                                    initial_states=None if initial_states is None
                                    else initial_states.float())
    return _epilogue(y[:, :L], x, D, z), final


# ---------------------------------------------------------------------------
# Per-stage references (inputs/outputs match the kernels exactly)
# ---------------------------------------------------------------------------

def chunk_cumsum_stage_ref(dt, A, Q, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf"))):
    """-> dt_out, dA_cumsum, both (b, h, nchunks, Q) fp32."""
    d = process_dt(dt, dt_bias, dt_softplus, dt_limit)
    d = rearrange(d, "b (c l) h -> b h c l", l=Q)
    return d, torch.cumsum(d * A.float()[None, :, None, None], dim=-1)


def bmm_chunk_stage_ref(C, B, Q):
    """-> CB (b, c, g, Q, Q) fp32."""
    Cc = rearrange(C.float(), "b (c l) g n -> b c g l n", l=Q)
    Bc = rearrange(B.float(), "b (c l) g n -> b c g l n", l=Q)
    return torch.einsum("bcgin,bcgjn->bcgij", Cc, Bc)


def chunk_state_stage_ref(B, x, dt_out, dA_cs):
    """-> states (b, c, h, p, n) fp32, B scaled and rounded to bf16 like the kernel."""
    H, Q = x.shape[2], dt_out.shape[-1]
    Bh = rearrange(_expand_groups(B.float(), H), "b (c l) h n -> b h c l n", l=Q)
    w = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(max=0)) * dt_out           # (b, h, c, l)
    Bs = (Bh * w[..., None]).to(B.dtype).float()
    xc = rearrange(x.float(), "b (c l) h p -> b h c l p", l=Q)
    return torch.einsum("bhclp,bhcln->bchpn", xc, Bs)


def state_passing_stage_ref(states, dA_cs, initial_states=None):
    """states (b, c, h, p, n) fp32 -> (states entering each chunk (fp32), final)."""
    s = (initial_states.float().clone() if initial_states is not None
         else torch.zeros_like(states[:, 0]))
    outs = []
    for c in range(states.shape[1]):
        outs.append(s)
        s = s * torch.exp(dA_cs[:, :, c, -1])[..., None, None] + states[:, c]
    return torch.stack(outs, dim=1), s


def chunk_scan_stage_ref(CB, x, dt_out, dA_cs, C, prev_states, D=None, z=None):
    """-> (out, out_x or None) fp32; CB operand rounded to bf16 like the kernel."""
    Bz, L, H, P = x.shape
    _, _, G, Q, _ = CB.shape
    CBh = repeat(CB, "b c g i j -> b c (g r) i j", r=H // G)
    seg = (dA_cs[..., :, None] - dA_cs[..., None, :]).clamp(max=0)           # (b, h, c, i, j)
    Lmat = torch.exp(seg) * dt_out[..., None, :]
    causal = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool))
    M = (CBh * rearrange(Lmat, "b h c i j -> b c h i j")).masked_fill(~causal, 0)
    M = M.to(x.dtype).float()
    xc = rearrange(x.float(), "b (c l) h p -> b c l h p", l=Q)
    y = torch.einsum("bchij,bcjhp->bcihp", M, xc)
    Ch = rearrange(_expand_groups(C.float(), H), "b (c l) h n -> b c l h n", l=Q)
    y_off = torch.einsum("bclhn,bchpn->bclhp", Ch, prev_states.float())
    y_off = y_off * torch.exp(rearrange(dA_cs, "b h c l -> b c l h"))[..., None]
    y = rearrange(y + y_off, "b c l h p -> b (c l) h p")
    if D is not None:
        y = y + x.float() * (D.float() if D.dim() == 2 else D.float()[:, None])
    if z is None:
        return y, None
    return y * F.silu(z.float()), y

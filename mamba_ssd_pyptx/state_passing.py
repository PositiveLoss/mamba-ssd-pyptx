"""Stage 4 — ``state_passing_fwd``: the sequential recurrence across chunks.

    s_0     = initial_states (or 0)
    out[c]  = s_c                                   (stored as bf16, the MMA operand dtype of stage 5)
    s_{c+1} = exp(dA_cumsum[b, h, c, Q-1]) * s_c + states[c]
    final   = s_NC                                  (f32)

Pure streaming, no tensor cores: each thread owns 4 consecutive f32 of
the flattened (p, n) state and walks the chunks in order, so the only
serial dependency is a single FMA per element per chunk. The chunk loop
is unrolled ``U`` times and issues all ``U`` loads up front so their
latencies overlap.
"""
from __future__ import annotations

import functools

from pyptx import Tile, kernel, ptx, reg
from pyptx.types import b32, b64, bf16, f32

from ._lib import LOG2E, fimm, gaddr, sreg, zero_fill

THREADS = 128
VEC = 4


@functools.lru_cache(maxsize=None)
def build_state_passing(Bz: int, NC: int, H: int, D: int, Q: int, *, has_init: bool):
    """``D`` is the flattened state size headdim * dstate."""
    assert D % (THREADS * VEC) == 0
    U = next(u for u in (4, 2, 1) if NC % u == 0)

    in_specs = [Tile(Bz, NC, H, D, f32), Tile(Bz, H, NC, Q, f32)]
    if has_init:
        in_specs.append(Tile(Bz, H, D, f32))

    def body(st_in, dA_cs, init, st_out, final):
        if init is None:
            pin, pcs, pout, pfin = ptx.global_ptrs(st_in, dA_cs, st_out, final)
        else:
            pin, pcs, pinit, pout, pfin = ptx.global_ptrs(st_in, dA_cs, init, st_out, final)
        bx = sreg(ptx.special.ctaid.x())
        h = sreg(ptx.special.ctaid.y())
        b = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        e = ((bx * THREADS) + tid) << 2           # first of this thread's 4 elements

        acc = reg.array(f32, VEC)
        if init is None:
            zero_fill(acc)
        else:
            ptx.inst.ld.global_.v4.f32([acc[i] for i in range(VEC)],
                                       ptx.addr(gaddr(pinit, (b * H + h) * D + e, 4)))

        p_in = reg.scalar(b64)
        p_out = reg.scalar(b64)
        p_cs = reg.scalar(b64)
        ptx.inst.mov.b64(p_in, gaddr(pin, (b * NC * H + h) * D + e, 4))
        ptx.inst.mov.b64(p_out, gaddr(pout, (b * NC * H + h) * D + e, 2))
        ptx.inst.mov.b64(p_cs, gaddr(pcs, (b * H + h) * NC * Q + (Q - 1), 4))
        step_in = H * D * 4                       # bytes between chunk c and c+1
        step_out = H * D * 2

        v = [reg.array(f32, VEC) for _ in range(U)]
        dec = reg.array(f32, U)
        pk = reg.array(b32, 2)

        def unrolled_body():
            for u in range(U):
                ptx.inst.ld.global_.v4.f32([v[u][i] for i in range(VEC)],
                                           ptx.addr(p_in, u * step_in) if u else ptx.addr(p_in))
                ptx.inst.ld.global_.f32(dec[u], ptx.addr(p_cs, u * Q * 4) if u else ptx.addr(p_cs))
            for u in range(U):
                ptx.inst.cvt.rn.bf16x2.f32(pk[0], acc[1], acc[0])
                ptx.inst.cvt.rn.bf16x2.f32(pk[1], acc[3], acc[2])
                ptx.inst.st.global_.v2.b32(ptx.addr(p_out, u * step_out) if u else ptx.addr(p_out),
                                           [pk[0], pk[1]])
                ptx.inst.mul.f32(dec[u], dec[u], fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(dec[u], dec[u])
                for i in range(VEC):
                    ptx.inst.fma.rn.f32(acc[i], acc[i], dec[u], v[u][i])
            ptx.inst.add.s64(p_in, p_in, U * step_in)
            ptx.inst.add.s64(p_out, p_out, U * step_out)
            ptx.inst.add.s64(p_cs, p_cs, U * Q * 4)

        if NC // U <= 4:
            for _ in range(NC // U):
                unrolled_body()
        else:
            for _ in ptx.range_(0, NC // U):
                unrolled_body()

        ptx.inst.st.global_.v4.f32(ptx.addr(gaddr(pfin, (b * H + h) * D + e, 4)),
                                   [acc[i] for i in range(VEC)])
        ptx.ret()

    if has_init:
        def state_passing_fwd(st_in, dA_cs, init, st_out, final):
            body(st_in, dA_cs, init, st_out, final)
    else:
        def state_passing_fwd(st_in, dA_cs, st_out, final):
            body(st_in, dA_cs, None, st_out, final)

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, NC, H, D, bf16), Tile(Bz, H, D, f32)),
        grid=(D // (THREADS * VEC), H, Bz),
        block=(THREADS, 1, 1),
        arch="auto",
    )(state_passing_fwd)

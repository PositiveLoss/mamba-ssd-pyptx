"""Stage 1 — ``chunk_cumsum_fwd``.

    dt_out[b, h, c, t]    = clamp(softplus?(dt[b, c*Q + t, h] + dt_bias[h]), dt_min, dt_max)
    dA_cumsum[b, h, c, t] = sum_{s <= t} dt_out[b, h, c, s] * A[h]

One warp per (batch, chunk, head). Lane ``l`` owns the ``E = Q / 32``
consecutive positions ``l*E .. l*E + E - 1``: it scans them serially in
registers, then the 32 lane totals are scanned with five
``shfl.sync.up`` steps and each lane adds the exclusive prefix of the
lanes before it.
"""
from __future__ import annotations

import functools
import math

from pyptx import Tile, kernel, ptx, reg
from pyptx.types import f32, pred, u32

from ._lib import LN2, LOG2E, fimm, gaddr, sreg

WARPS = 4


@functools.lru_cache(maxsize=None)
def build_chunk_cumsum(Bz: int, L: int, H: int, Q: int, *, has_bias: bool,
                       softplus: bool, dt_min: float, dt_max: float,
                       L_valid: int):
    assert Q % 32 == 0 and L % Q == 0
    NC = L // Q
    E = Q // 32

    in_specs = [Tile(Bz, L, H, f32), Tile(H, f32)]
    if has_bias:
        in_specs.append(Tile(H, f32))

    def body(dt, A, bias, dt_out, dA_cs):
        if bias is None:
            p_dt, p_A, p_out, p_cs = ptx.global_ptrs(dt, A, dt_out, dA_cs)
        else:
            p_dt, p_A, p_bias, p_out, p_cs = ptx.global_ptrs(dt, A, bias, dt_out, dA_cs)
        c = sreg(ptx.special.ctaid.x())
        b = sreg(ptx.special.ctaid.y())
        hz = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        lane = tid & 31
        h = (hz << 2) + (tid >> 5)
        if H % WARPS:
            ptx.ret(pred=h >= H)            # whole warp leaves together

        a_h = reg.scalar(f32)
        ptx.inst.ld.global_.f32(a_h, ptx.addr(gaddr(p_A, h, 4)))
        if bias is not None:
            bias_h = reg.scalar(f32)
            ptx.inst.ld.global_.f32(bias_h, ptx.addr(gaddr(p_bias, h, 4)))

        t0 = c * Q + lane * E                    # position inside the sequence
        p_in = gaddr(p_dt, (b * L + t0) * H + h, 4)
        v = reg.array(f32, E)
        for e in range(E):
            ptx.inst.ld.global_.f32(v[e], ptx.addr(p_in, e * H * 4) if e else ptx.addr(p_in))

        tmp = reg.scalar(f32)
        u = reg.scalar(f32)
        big = reg.scalar(pred)
        tiny = reg.scalar(pred)
        for e in range(E):
            x = v[e]
            if bias is not None:
                ptx.inst.add.f32(x, x, bias_h)
            if softplus:
                # softplus(x) = log1p(exp(x)) for x <= 20, else x.
                # log1p(w) = log(1 + w) * w / ((1 + w) - 1) keeps full relative
                # precision for small w (Goldberg's trick).
                w = reg.scalar(f32)
                ptx.inst.mul.f32(w, x, fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(w, w)
                ptx.inst.add.f32(u, w, fimm(1.0))
                ptx.inst.sub.f32(tmp, u, fimm(1.0))
                ptx.inst.setp.eq.f32(tiny, tmp, fimm(0.0))
                ptx.inst.div.rn.f32(tmp, w, tmp)
                ptx.inst.lg2.approx.ftz.f32(u, u)
                ptx.inst.mul.f32(u, u, fimm(LN2))
                ptx.inst.mul.f32(u, u, tmp)
                ptx.selp(f32, u, w, u, tiny)
                ptx.inst.setp.gt.f32(big, x, fimm(20.0))
                ptx.selp(f32, x, x, u, big)
            ptx.inst.max.f32(x, x, fimm(dt_min))
            if math.isfinite(dt_max):
                ptx.inst.min.f32(x, x, fimm(dt_max))
            if L_valid < L:                      # zero the padded tail
                ptx.inst.setp.ge.u32(big, t0 + e, L_valid)
                ptx.selp(f32, x, fimm(0.0), x, big)

        out_off = ((b * H + h) * NC + c) * Q + lane * E
        q_out = gaddr(p_out, out_off, 4)
        q_cs = gaddr(p_cs, out_off, 4)

        def store(ptr, arr):
            if E == 2:
                ptx.inst.st.global_.v2.f32(ptx.addr(ptr), [arr[0], arr[1]])
                return
            for i in range(0, E, 4):
                ptx.inst.st.global_.v4.f32(ptx.addr(ptr, 4 * i) if i else ptx.addr(ptr),
                                           [arr[i + j] for j in range(4)])

        store(q_out, v)

        # dA, then the serial in-lane inclusive scan.
        s = reg.array(f32, E)
        ptx.inst.mul.f32(s[0], v[0], a_h)
        for e in range(1, E):
            ptx.inst.fma.rn.f32(s[e], v[e], a_h, s[e - 1])
        tot = s[E - 1]
        incl = reg.scalar(f32)
        ptx.inst.mov.f32(incl, tot)
        has = reg.scalar(pred)
        for d in (1, 2, 4, 8, 16):
            ptx.inst.shfl.sync.up.b32(tmp, incl, d, 0, 0xFFFFFFFF)
            ptx.inst.setp.ge.u32(has, lane, d)
            ptx.inst.add.f32(incl, incl, tmp, pred=has)
        excl = reg.scalar(f32)
        ptx.inst.sub.f32(excl, incl, tot)
        for e in range(E):
            ptx.inst.add.f32(s[e], s[e], excl)
        store(q_cs, s)
        ptx.ret()

    if has_bias:
        def chunk_cumsum_fwd(dt, A, bias, dt_out, dA_cs):
            body(dt, A, bias, dt_out, dA_cs)
    else:
        def chunk_cumsum_fwd(dt, A, dt_out, dA_cs):
            body(dt, A, None, dt_out, dA_cs)

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32)),
        grid=(NC, Bz, (H + WARPS - 1) // WARPS),
        block=(32 * WARPS, 1, 1),
        arch="auto",
    )(chunk_cumsum_fwd)

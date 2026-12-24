"""Backward, the two memory-bound ends.

``build_dy_bwd``  (first): from dout (and z, out_x = pre-gate output, x, D)
    dy = dout * silu(z)                      (bf16; = dout without z)
    dz = dout * out_x * silu'(z)             (bf16)
    dD[h, p] += sum_rows dy * x              (fp32 accumulator, in place)

``build_dt_bwd``  (last): one warp per (b, c, h) chunk row, like chunk_cumsum
    d(dtA)  = reverse cumsum over the chunk of ddA
    ddt    += A * d(dtA);   dA[h] += sum dt * d(dtA)
    d(dt_raw) = ddt * [dt_min <= dt <= dt_max] * (sigmoid(dt_raw + bias) if softplus)
    dbias[h] += sum d(dt_raw)
"""
from __future__ import annotations

import math

from pyptx import Tile, kernel, ptx, reg
from pyptx.types import b32, bf16, f32, pred

from ._cache import cached_build
from ._lib import LN2, LOG2E, bf16x2_to_f32, fimm, gaddr, make_entry, silu_, sreg

THREADS = 128


@cached_build
def build_dy_bwd(Bz: int, L: int, H: int, P: int, *, has_z: bool, has_D: bool, rows_per_cta: int,
                 dy_only: bool = False, residual: bool = False):
    """Grid: column groups of 8 (16 bytes) x row slabs. Each thread owns 8 fixed columns."""
    assert not residual or (has_z and not dy_only and not has_D)
    assert has_z or has_D
    assert not dy_only or (has_z and not has_D)
    COLS = H * P // 8
    R = rows_per_cta
    NR = Bz * L
    assert NR % R == 0 and R % 4 == 0
    in_specs = [Tile(Bz, L, H, P, bf16)]                    # dout
    if dy_only:
        in_specs.append(Tile(Bz, L, H, P, bf16))
    elif has_z:
        in_specs += [Tile(Bz, L, H, P, bf16), Tile(Bz, L, H, P, bf16)]   # z, out_x
    if has_D:
        in_specs += [Tile(Bz, L, H, P, bf16), Tile(H, P, f32)]          # x, dD accumulator
    out_specs = (Tile(Bz, L, H, P, bf16), Tile(Bz, L, H, P, bf16)) if has_z else ()

    if dy_only:
        out_specs = (Tile(Bz, L, H, P, bf16),)

    if residual:
        out_specs = (*out_specs, Tile(Bz, L, H, P, bf16))

    def body(dout, z, ox, x, dD, dy, dz, err):
        ptrs = list(ptx.global_ptrs(*[t for t in (dout, z, ox, x, dD, dy, dz, err) if t is not None]))
        it = iter(ptrs)
        pdo = next(it)
        pz = next(it) if z is not None else None
        pox = next(it) if ox is not None else None
        px, pdD = (next(it), next(it)) if has_D else (None, None)
        pdy = next(it) if dy is not None else None
        pdz = next(it) if dz is not None else None

        perr = next(it) if residual else None
        col = (sreg(ptx.special.ctaid.x()) << 7) + sreg(ptx.special.tid.x())
        slab = sreg(ptx.special.ctaid.y())
        if COLS % THREADS:
            ptx.ret(pred=col >= COLS)
        elem0 = (slab * R) * (H * P) + (col << 3)
        g = {n: gaddr(p, elem0, 2) for n, p in (("do", pdo), ("z", pz), ("ox", pox), ("x", px),
                                               ("dy", pdy), ("dz", pdz), ("err", perr)) if p is not None}
        acc = reg.array(f32, 8)
        if has_D:
            for i in range(8):
                ptx.inst.mov.f32(acc[i], fimm(0.0))
        U = 4
        vals = {n: [reg.array(b32, 4) for _ in range(U)] for n in ("do", "z", "ox", "x") if n in g}
        outy = reg.array(b32, 4)
        outz = reg.array(b32, 4)
        errv = reg.array(b32, 4)
        sg = reg.scalar(f32)
        t1 = reg.scalar(f32)
        RB = H * P * 2

        for _ in ptx.range_(0, R // U):
            for u in range(U):
                for n, arr in vals.items():
                    ptx.inst.ld.global_.v4.b32([arr[u][i] for i in range(4)],
                                               ptx.addr(g[n], u * RB) if u else ptx.addr(g[n]))
            for u in range(U):
                for i in range(4):
                    dl, dh = bf16x2_to_f32(vals["do"][u][i])
                    if dy_only:
                        zl, zh = bf16x2_to_f32(vals["z"][u][i])
                        for d_, z_ in ((dl, zl), (dh, zh)):
                            silu_(sg, z_)
                            ptx.inst.mul.f32(d_, d_, sg)
                        ptx.inst.cvt.rn.bf16x2.f32(outy[i], dh, dl)
                    elif has_z:
                        zl, zh = bf16x2_to_f32(vals["z"][u][i])
                        yl, yh = bf16x2_to_f32(vals["ox"][u][i])
                        res_z = []
                        for d_, z_, y_ in ((dl, zl, yl), (dh, zh, yh)):
                            # s = sigmoid(z); silu = z s; silu' = s (1 + z (1 - s))
                            ptx.inst.mul.f32(sg, z_, fimm(-LOG2E))
                            ptx.inst.ex2.approx.ftz.f32(sg, sg)
                            ptx.inst.add.f32(sg, sg, fimm(1.0))
                            ptx.inst.rcp.approx.ftz.f32(sg, sg)
                            ptx.inst.sub.f32(t1, fimm(1.0), sg)
                            ptx.inst.fma.rn.f32(t1, z_, t1, fimm(1.0))
                            ptx.inst.mul.f32(t1, t1, sg)                 # silu'(z)
                            ptx.inst.mul.f32(t1, t1, y_)
                            ptx.inst.mul.f32(t1, t1, d_)                 # dz
                            ptx.inst.mul.f32(sg, sg, z_)                 # silu(z)
                            ptx.inst.mul.f32(d_, d_, sg)                 # dy (in place)
                            res_z.append(reg.scalar(f32))
                            ptx.inst.mov.f32(res_z[-1], t1)
                        ptx.inst.cvt.rn.bf16x2.f32(outz[i], res_z[1], res_z[0])
                        ptx.inst.cvt.rn.bf16x2.f32(outy[i], dh, dl)
                    if residual:
                        # Keep the low part of dout * silu(z) for the diagonal-block GEMM.
                        ql, qh = bf16x2_to_f32(outy[i])
                        ptx.inst.sub.f32(ql, dl, ql)
                        ptx.inst.sub.f32(qh, dh, qh)
                        ptx.inst.cvt.rn.bf16x2.f32(errv[i], qh, ql)
                    if has_D:
                        xl, xh = bf16x2_to_f32(vals["x"][u][i])
                        ptx.inst.fma.rn.f32(acc[2 * i], dl, xl, acc[2 * i])
                        ptx.inst.fma.rn.f32(acc[2 * i + 1], dh, xh, acc[2 * i + 1])
                if has_z:
                    ptx.inst.st.global_.v4.b32(ptx.addr(g["dy"], u * RB) if u else ptx.addr(g["dy"]),
                                               [outy[i] for i in range(4)])
                    if residual:
                        ptx.inst.st.global_.v4.b32(ptx.addr(g["err"], u * RB) if u else ptx.addr(g["err"]),
                                                   [errv[i] for i in range(4)])
                    if not dy_only:
                        ptx.inst.st.global_.v4.b32(ptx.addr(g["dz"], u * RB) if u else ptx.addr(g["dz"]),
                                                   [outz[i] for i in range(4)])
            for p in g.values():
                ptx.inst.add.s64(p, p, U * RB)
        if has_D:
            g_dD = gaddr(pdD, col << 3, 4)
            for i in range(8):
                ptx.inst.red.global_.add.f32(ptx.addr(g_dD, 4 * i) if i else ptx.addr(g_dD), acc[i])
        ptx.ret()

    names = ["dout"] + (["z", "out_x"] if has_z else []) + (["x", "dD"] if has_D else []) \
        + (["dy", "dz"] if has_z else [])
    if dy_only:
        names = ["dout", "z", "dy"]
    if residual:
        names.append("err")
    entry = make_entry("dy_bwd", ("dout", "z", "out_x", "x", "dD", "dy", "dz", "err"), names, body)
    return kernel(
        in_specs=tuple(in_specs),
        out_specs=out_specs,
        grid=((COLS + THREADS - 1) // THREADS, NR // R, 1),
        block=(THREADS, 1, 1),
        arch="auto",
    )(entry)


@cached_build
def build_dt_bwd(Bz: int, L: int, H: int, Q: int, *, has_bias: bool, softplus: bool,
                 dt_min: float, dt_max: float, L_valid: int):
    assert Q % 32 == 0 and L % Q == 0
    NC = L // Q
    E = Q // 32
    WARPS = 4
    in_specs = [Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32),
                Tile(Bz, L, H, f32), Tile(H, f32)]                 # ddA, ddt, dt_out, dt raw, A
    if has_bias:
        in_specs.append(Tile(H, f32))
    in_specs.append(Tile(H, f32))                                   # dA accumulator
    if has_bias:
        in_specs.append(Tile(H, f32))                               # dbias accumulator

    def body(ddA, ddt, dt_out, dt, A, bias, dA, dbias, ddt_raw):
        ptrs = list(ptx.global_ptrs(*[t for t in (ddA, ddt, dt_out, dt, A, bias, dA, dbias, ddt_raw)
                                      if t is not None]))
        it = iter(ptrs)
        p_dda, p_ddt, p_dto, p_dt, p_A = (next(it) for _ in range(5))
        p_bias = next(it) if has_bias else None
        p_dA = next(it)
        p_db = next(it) if has_bias else None
        p_out = next(it)

        c = sreg(ptx.special.ctaid.x())
        b = sreg(ptx.special.ctaid.y())
        hz = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        lane = tid & 31
        h = (hz << 2) + (tid >> 5)
        if H % WARPS:
            ptx.ret(pred=h >= H)

        a_h = reg.scalar(f32)
        ptx.inst.ld.global_.f32(a_h, ptx.addr(gaddr(p_A, h, 4)))
        if has_bias:
            bias_h = reg.scalar(f32)
            ptx.inst.ld.global_.f32(bias_h, ptx.addr(gaddr(p_bias, h, 4)))

        row = ((b * H + h) * NC + c) * Q + lane * E
        gA_, gT_, gO_ = gaddr(p_dda, row, 4), gaddr(p_ddt, row, 4), gaddr(p_dto, row, 4)
        t0 = c * Q + lane * E
        g_raw = gaddr(p_dt, (b * L + t0) * H + h, 4)
        g_out = gaddr(p_out, (b * L + t0) * H + h, 4)
        dda = reg.array(f32, E)
        ddtv = reg.array(f32, E)
        dto = reg.array(f32, E)
        raw = reg.array(f32, E)

        def load(ptr, arr):
            if E == 2:
                ptx.inst.ld.global_.v2.f32([arr[0], arr[1]], ptx.addr(ptr))
                return
            for i in range(0, E, 4):
                ptx.inst.ld.global_.v4.f32([arr[i + j] for j in range(4)],
                                           ptx.addr(ptr, 4 * i) if i else ptx.addr(ptr))
        load(gA_, dda)
        load(gT_, ddtv)
        load(gO_, dto)
        for e in range(E):
            ptx.inst.ld.global_.f32(raw[e], ptx.addr(g_raw, e * H * 4) if e else ptx.addr(g_raw))

        # reverse (suffix) cumsum of ddA within the chunk
        for e in range(E - 2, -1, -1):
            ptx.inst.add.f32(dda[e], dda[e], dda[e + 1])
        tot = reg.scalar(f32)
        ptx.inst.mov.f32(tot, dda[0])
        incl = reg.scalar(f32)
        ptx.inst.mov.f32(incl, tot)
        tmp = reg.scalar(f32)
        has = reg.scalar(pred)
        for d in (1, 2, 4, 8, 16):
            ptx.inst.shfl.sync.down.b32(tmp, incl, d, 31, 0xFFFFFFFF)
            ptx.inst.setp.lt.u32(has, lane, 32 - d)
            ptx.inst.add.f32(incl, incl, tmp, pred=has)
        excl = reg.scalar(f32)
        ptx.inst.sub.f32(excl, incl, tot)

        sum_dA = reg.scalar(f32)
        sum_db = reg.scalar(f32)
        ptx.inst.mov.f32(sum_dA, fimm(0.0))
        ptx.inst.mov.f32(sum_db, fimm(0.0))
        x = reg.scalar(f32)
        w = reg.scalar(f32)
        u = reg.scalar(f32)
        sp = reg.scalar(f32)
        ok = reg.scalar(pred)
        q = reg.scalar(pred)
        for e in range(E):
            r = dda[e]
            ptx.inst.add.f32(r, r, excl)                       # d(dt*A)_t
            ptx.inst.fma.rn.f32(sum_dA, dto[e], r, sum_dA)
            g_ = ddtv[e]
            ptx.inst.fma.rn.f32(g_, a_h, r, g_)                # total d(dt_out)
            ptx.inst.mov.f32(x, raw[e])
            if has_bias:
                ptx.inst.add.f32(x, x, bias_h)
            if softplus:
                # sp = softplus(x) exactly as the forward computes it
                ptx.inst.mul.f32(w, x, fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(w, w)
                ptx.inst.add.f32(u, w, fimm(1.0))
                ptx.inst.sub.f32(tmp, u, fimm(1.0))
                ptx.inst.setp.eq.f32(q, tmp, fimm(0.0))
                ptx.inst.div.rn.f32(tmp, w, tmp)
                ptx.inst.lg2.approx.ftz.f32(sp, u)
                ptx.inst.mul.f32(sp, sp, fimm(LN2))
                ptx.inst.mul.f32(sp, sp, tmp)
                ptx.selp(f32, sp, w, sp, q)
                ptx.inst.setp.gt.f32(q, x, fimm(20.0))
                ptx.selp(f32, sp, x, sp, q)
                # sigmoid(x) = w / (1 + w)  (w = e^x); for x > 20 it is 1
                ptx.inst.div.rn.f32(u, w, u)
                ptx.selp(f32, u, fimm(1.0), u, q)
                ptx.inst.mul.f32(g_, g_, u)
            else:
                ptx.inst.mov.f32(sp, x)
            ptx.inst.setp.ge.f32(ok, sp, fimm(dt_min))
            if math.isfinite(dt_max):
                ptx.inst.setp.le.and_.f32(ok, sp, fimm(dt_max), ok)
            if L_valid < L:
                ptx.inst.setp.lt.and_.u32(ok, t0 + e, L_valid, ok)
            ptx.selp(f32, g_, g_, fimm(0.0), ok)
            ptx.inst.add.f32(sum_db, sum_db, g_)
            ptx.inst.st.global_.f32(ptx.addr(g_out, e * H * 4) if e else ptx.addr(g_out), g_)
        lane0 = reg.scalar(pred)
        ptx.inst.setp.eq.u32(lane0, lane, 0)
        ptx.warp.reduce_sum(sum_dA)
        ptx.inst.red.global_.add.f32(ptx.addr(gaddr(p_dA, h, 4)), sum_dA, pred=lane0)
        if has_bias:
            ptx.warp.reduce_sum(sum_db)
            ptx.inst.red.global_.add.f32(ptx.addr(gaddr(p_db, h, 4)), sum_db, pred=lane0)
        ptx.ret()

    names = ["ddA", "ddt", "dt_out", "dt", "A"] + (["bias"] if has_bias else []) + ["dA"] \
        + (["dbias"] if has_bias else []) + ["ddt_raw"]
    entry = make_entry("dt_bwd", ("ddA", "ddt", "dt_out", "dt", "A", "bias", "dA", "dbias", "ddt_raw"),
                       names, body)
    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, L, H, f32),),
        grid=(NC, Bz, (H + WARPS - 1) // WARPS),
        block=(32 * WARPS, 1, 1),
        arch="auto",
    )(entry)

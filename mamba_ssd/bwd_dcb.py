"""Backward, diagonal blocks: dCB and the intra-chunk dA / dt terms.

For one (batch b, chunk c, group g) and a 64 x 64 tile (i-block ib, j-block
jb <= ib) of the Q x Q chunk, looping over the group's heads h:

    dM[i,j]   = dy_h[i,:] . x_h[j,:]                     (mma, K = headdim)
    dME       = dM * exp(min(a_i - a_j, 0)) * [j <= i]
    dCB      += dME * dt_j                               (summed over heads)
    ddA_h[i] += sum_j dME CB dt_j;   ddA_h[j] -= sum_i dME CB dt_j
    ddt_h[j] += sum_i dME CB
    dD[h]     += sum_i dM[i, i]                          (scalar D per head)
    dD[h, p]  += sum_i dy[i, p] x[i, p]                  (``has_dD``; on diagonal tiles)

``ddA`` / ``ddt`` are fp32 (b, h, c, Q) accumulators updated in place with
``red.global.add``. With ``HS > 1`` head splits the heads of a group are
spread over HS CTAs, which then add into ``dCB`` atomically too (dCB must be
zeroed by the caller either way: tiles above the diagonal are never written).
"""
from __future__ import annotations

from pyptx import Tile, kernel, ptx, reg, smem
from pyptx.types import b16, bf16, f32, pred, u32

from ._cache import cached_build
from ._lib import (
    LOG2E,
    WarpMma,
    cp_async_tile,
    fimm,
    gaddr,
    ldsm_lane_offset,
    make_entry,
    smem_stride,
    sreg,
    udiv,
    xor_sum,
    zero_fill,
)

THREADS = 128


@cached_build
def build_dcb_bwd(Bz: int, L: int, H: int, P: int, G: int, Q: int, *, HS: int = 1,
                  has_dD: bool = False, min_ctas: int = 0, scalar_D: bool = False,
                  residual: bool = False):
    assert not scalar_D or has_dD
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and H % G == 0
    NC = L // Q
    HPG = H // G
    assert HPG % HS == 0
    HPS = HPG // HS                          # heads per CTA
    T = Q // 64
    NPB = P // 64
    S = smem_stride(64)
    TILE = 64 * S
    # items = (head, p-block) pairs; buffer parity must be static inside the
    # runtime head loop, so unroll two heads when NPB is odd
    UNR = 1 if NPB % 2 == 0 else (2 if HPS % 2 == 0 else 1)
    stages = 2 if (NPB * UNR) % 2 == 0 else 1
    SRED = (3 if residual else 2) * stages * TILE
    SMEM = SRED + 4 * 64 * 4

    in_specs = (Tile(Bz, L, H, P, bf16), Tile(Bz, L, H, P, bf16), Tile(Bz, H, NC, Q, f32),
                Tile(Bz, H, NC, Q, f32), Tile(Bz, NC, G, Q, Q, f32),
                Tile(Bz, NC, G, Q, Q, f32), Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32))
    if scalar_D:
        in_specs = (*in_specs, Tile(H, f32))
    elif has_dD:
        in_specs = (*in_specs, Tile(H, P, f32))          # dD accumulator: sum over rows of dy * x

    if residual:
        in_specs = (*in_specs, Tile(Bz, L, H, P, bf16))

    def body(dy, x, dt, dA_cs, CB, dCB, ddA, ddt, dD, err):
        ptrs = ptx.global_ptrs(*[t for t in (dy, x, dt, dA_cs, CB, dCB, ddA, ddt, dD, err) if t is not None])
        pdy, px, pdt, pcs, pcb, pdcb, pdda, pddt = ptrs[:8]
        pdD = ptrs[8] if dD is not None else None
        bt = sreg(ptx.special.ctaid.x())
        hs = sreg(ptx.special.ctaid.y())
        bcg = sreg(ptx.special.ctaid.z())
        ib = udiv(bt, T)
        jb = bt - ib * T
        skip = reg.scalar(pred)
        ptx.inst.setp.gt.u32(skip, jb, ib)
        ptx.ret(pred=skip)

        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        gid = lane >> 2
        tig = lane & 3
        bc = udiv(bcg, G)
        g = bcg - bc * G
        b = udiv(bc, NC)
        c = bc - b * NC
        h0 = g * HPG + hs * HPS
        s0 = smem.base()

        # fragment coordinates (within the 64 x 64 tile)
        r_loc = (warp << 4) + gid                 # rows r_loc, r_loc + 8
        c_loc = tig << 1                          # cols nf*8 + c_loc + {0, 1}
        i_glob = (ib << 6) + r_loc
        j_glob = (jb << 6) + c_loc

        # CB tile in the fragment layout, loaded once
        cbv = reg.array(f32, 32)
        g_cb = gaddr(pcb, (bcg * Q + i_glob) * Q + j_glob, 4)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * Q * 4 + nf * 32
                ptx.inst.ld.global_.v2.f32([cbv[4 * nf + 2 * half], cbv[4 * nf + 2 * half + 1]],
                                           ptx.addr(g_cb, off) if off else ptx.addr(g_cb))

        # operand streams: dy rows of block ib, x rows of block jb, for head h0
        row0 = b * L + c * Q
        load_dy = cp_async_tile(gaddr(pdy, ((row0 + (ib << 6)) * H + h0) * P, 2), s0, rows=64,
                                row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                                nthreads=THREADS)
        load_x = cp_async_tile(gaddr(px, ((row0 + (jb << 6)) * H + h0) * P, 2), s0 + stages * TILE,
                               rows=64, row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        if residual:
            load_err = cp_async_tile(gaddr(ptrs[-1], ((row0 + (ib << 6)) * H + h0) * P, 2),
                                     s0 + 2 * stages * TILE, rows=64, row_bytes=128, g_row_bytes=H * P * 2,
                                     s_stride=S, tid=tid, nthreads=THREADS)
        a_lane = (warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk")
        b_lane = ldsm_lane_offset(lane, S, "b_nk")
        a_addr = [s0 + (a_lane + st * TILE) for st in range(stages)]
        b_addr = [s0 + (b_lane + (stages + st) * TILE) for st in range(stages)]

        # per-head scalars: (b, h, c) rows of dt / dA_cs
        dtc0 = ((b * H + h0) * NC + c) * Q
        g_ai = gaddr(pcs, dtc0 + i_glob, 4)
        g_aj = gaddr(pcs, dtc0 + j_glob, 4)
        g_dtj = gaddr(pdt, dtc0 + j_glob, 4)
        g_ddA_i = gaddr(pdda, dtc0 + i_glob, 4)
        # Each column shares dt_j. Reduce ddt once, then use -dt_j * ddt_j for ddA.
        col_owner = tid < 64
        col_j = tid & 63
        g_col = gaddr(pdda, dtc0 + (jb << 6) + col_j, 4)       # ddA row; ddt at a fixed offset
        g_col_t = gaddr(pddt, dtc0 + (jb << 6) + col_j, 4)
        g_col_dt = gaddr(pdt, dtc0 + (jb << 6) + col_j, 4)
        col_dt = reg.scalar(f32)
        s_red_w = s0 + (SRED + (warp * 64 + c_loc) * 4)         # [warp][64] f32
        s_red_r = s0 + (SRED + (col_j) * 4)

        mm = WarpMma(nfrag=8)
        dcb = reg.array(f32, 32)
        zero_fill(dcb)
        ai = reg.array(f32, 2)
        aj = reg.array(f32, 16)
        dtj = reg.array(f32, 16)
        e = reg.scalar(f32)
        u = reg.scalar(f32)
        rowR = reg.array(f32, 2)
        colT = reg.array(f32, 16)
        red4 = reg.array(f32, 4)
        msk = reg.scalar(pred)
        lane_t0 = reg.scalar(pred)
        lane_g0 = reg.scalar(pred)
        ptx.inst.setp.eq.u32(lane_t0, tig, 0)
        ptx.inst.setp.eq.u32(lane_g0, gid, 0)
        it_next = reg.scalar(u32, init=1)
        if scalar_D:
            # For D[h], sum the diagonal of the existing dy @ x.T tile.
            # Row = 16*warp + gid + 8*r, column = 8*nf + 2*tig + ee.
            # On the diagonal nf = 2*warp+r and gid = 2*tig+ee.
            diag = reg.scalar(pred)
            ptx.inst.setp.eq.u32(diag, ib, jb)
            trace_lanes = [gid == (tig << 1) + ee for ee in range(2)]
            match_warp = [warp == w for w in range(4)]
            g_dD = gaddr(pdD, h0, 4)
            ddv = reg.scalar(f32)
            part = reg.scalar(f32)
        elif dD is not None:
            # dD on diagonal tiles (ib == jb): the SMEM dy and x tiles hold the same rows.
            # thread -> column tid & 63, rows 32 * (tid >> 6) .. + 32
            diag = reg.scalar(pred)
            ptx.inst.setp.eq.u32(diag, ib, jb)
            d_col = tid & 63
            d_r0 = tid >> 6
            s_dd = s0 + (d_r0 * 32 * S + (d_col << 1))
            g_dD = gaddr(pdD, h0 * P + d_col, 4)
            ddv = reg.scalar(f32)
            hb = reg.scalar(b16)
            hf = reg.scalar(f32)
            hx = reg.scalar(f32)
        have = reg.scalar(pred)
        NIT = HPS // UNR

        def issue(item: int, buf: int, p=None):
            u_h, pb = divmod(item, NPB)
            off = u_h * P * 2 + pb * 128
            load_dy(off, buf * TILE, pred=p)
            load_x(off, buf * TILE, pred=p)
            if residual:
                load_err(off, buf * TILE, pred=p)
            ptx.cp.async_.commit_group()

        def head_scalars(u_h: int):
            o = u_h * NC * Q * 4
            ptx.inst.ld.global_.f32(col_dt, ptx.addr(g_col_dt, o))
            for r in range(2):
                ptx.inst.ld.global_.f32(ai[r], ptx.addr(g_ai, o + r * 32))
            for nf in range(8):
                so = o + nf * 32
                ptx.inst.ld.global_.v2.f32([aj[2 * nf], aj[2 * nf + 1]], ptx.addr(g_aj, so) if so else ptx.addr(g_aj))
                ptx.inst.ld.global_.v2.f32([dtj[2 * nf], dtj[2 * nf + 1]],
                                           ptx.addr(g_dtj, so) if so else ptx.addr(g_dtj))

        def head_epilogue(u_h: int):
            zero_fill(rowR)
            zero_fill(colT)
            for nf in range(8):
                for q in range(4):
                    r, ee = q >> 1, q & 1
                    k = 4 * nf + q
                    ptx.inst.sub.f32(e, ai[r], aj[2 * nf + ee])
                    ptx.inst.min.f32(e, e, fimm(0.0))
                    ptx.inst.mul.f32(e, e, fimm(LOG2E))
                    ptx.inst.ex2.approx.ftz.f32(e, e)
                    # causal: j > i -> 0   (j - i = (jb-ib)*64 + nf*8 + ee - 8r + c_loc - r_loc)
                    ptx.inst.setp.gt.u32(msk, j_glob + (nf * 8 + ee), i_glob + 8 * r)
                    ptx.selp(f32, e, fimm(0.0), e, msk)
                    ptx.inst.mul.f32(e, mm.acc[k], e)                     # dME
                    ptx.inst.fma.rn.f32(dcb[k], e, dtj[2 * nf + ee], dcb[k])
                    ptx.inst.mul.f32(u, e, cbv[k])                        # dME * CB
                    ptx.inst.add.f32(colT[2 * nf + ee], colT[2 * nf + ee], u)
                    ptx.inst.mul.f32(u, u, dtj[2 * nf + ee])              # R
                    ptx.inst.add.f32(rowR[r], rowR[r], u)
            o = u_h * NC * Q * 4
            for r in range(2):
                xor_sum(rowR[r], (1, 2))
                ptx.inst.red.global_.add.f32(ptx.addr(g_ddA_i, o + r * 32), rowR[r], pred=lane_t0)
            for k in range(16):
                xor_sum(colT[k], (4, 8, 16))
            for nf in range(8):
                for ee in range(2):
                    k = 2 * nf + ee
                    so = (nf * 8 + ee) * 4
                    ptx.inst.st.shared.f32(ptx.addr(s_red_w, so), colT[k], pred=lane_g0)
            ptx.bar.sync(0)
            for w in range(4):
                so = w * 64 * 4
                ptx.inst.ld.shared.f32(red4[w], ptx.addr(s_red_r, so) if so else ptx.addr(s_red_r))
            ptx.inst.add.f32(red4[0], red4[0], red4[1])
            ptx.inst.add.f32(red4[2], red4[2], red4[3])
            ptx.inst.add.f32(red4[0], red4[0], red4[2])
            ptx.inst.red.global_.add.f32(ptx.addr(g_col_t, o), red4[0], pred=col_owner)
            ptx.inst.mul.f32(red4[0], red4[0], col_dt)
            ptx.inst.neg.f32(red4[0], red4[0])
            ptx.inst.red.global_.add.f32(ptx.addr(g_col, o), red4[0], pred=col_owner)

        NI = UNR * NPB                           # items per loop iteration
        issue(0, 0)
        for _ in ptx.range_(0, NIT):
            ptx.inst.setp.lt.u32(have, it_next, NIT)
            for item in range(NI):
                u_h, pb = divmod(item, NPB)
                buf = item % 2 if stages == 2 else 0
                if pb == 0:
                    zero_fill(mm.acc)
                    head_scalars(u_h)
                if stages == 2:
                    if item + 1 < NI:
                        issue(item + 1, 1 - buf)
                    else:
                        issue(NI, 1 - buf, p=have)       # first item of the next iteration
                    ptx.cp.async_.wait_group(1)
                else:
                    ptx.cp.async_.wait_group(0)
                ptx.bar.sync(0)
                mm.gemm(a_addr[buf], "a_mk", S, b_addr[buf], "b_nk", S, ksteps=4)
                if residual:
                    mm.gemm(a_addr[buf] + 2 * stages * TILE, "a_mk", S, b_addr[buf], "b_nk", S, ksteps=4)
                if scalar_D and pb == NPB - 1:
                    with ptx.if_(diag):
                        ptx.inst.mov.f32(ddv, fimm(0.0))
                        for ee in range(2):
                            for w in range(4):
                                ptx.inst.add.f32(part, mm.acc[8 * w + ee], mm.acc[8 * w + 6 + ee],
                                                 pred=match_warp[w])
                            ptx.inst.mov.f32(ddv, part, pred=trace_lanes[ee])
                        ptx.warp.reduce_sum(ddv)
                        ptx.inst.red.global_.add.f32(ptx.addr(g_dD, u_h * 4), ddv, pred=lane == 0)
                elif dD is not None and not scalar_D:
                    with ptx.if_(diag):
                        ptx.inst.mov.f32(ddv, fimm(0.0))
                        for rr in range(32):
                            so = buf * TILE + rr * S
                            ptx.inst.ld.shared.b16(hb, ptx.addr(s_dd, so) if so else ptx.addr(s_dd))
                            ptx.inst.cvt.f32.bf16(hf, hb)
                            ptx.inst.ld.shared.b16(hb, ptx.addr(s_dd, so + stages * TILE))
                            ptx.inst.cvt.f32.bf16(hx, hb)
                            ptx.inst.fma.rn.f32(ddv, hf, hx, ddv)
                        go = (u_h * P + pb * 64) * 4
                        ptx.inst.red.global_.add.f32(ptx.addr(g_dD, go) if go else ptx.addr(g_dD), ddv)
                ptx.bar.sync(0)
                if stages == 1:
                    if item + 1 < NI:
                        issue(item + 1, 0)
                    else:
                        issue(NI, 0, p=have)
                if pb == NPB - 1:
                    head_epilogue(u_h)
            # advance every per-head stream by UNR heads
            if residual:
                ptx.inst.add.s64(load_err.gptr, load_err.gptr, UNR * P * 2)
            for ptr in (load_dy.gptr, load_x.gptr):
                ptx.inst.add.s64(ptr, ptr, UNR * P * 2)
            for ptr in (g_ai, g_aj, g_dtj, g_ddA_i, g_col, g_col_t, g_col_dt):
                ptx.inst.add.s64(ptr, ptr, UNR * NC * Q * 4)
            if dD is not None:
                ptx.inst.add.s64(g_dD, g_dD, UNR * (1 if scalar_D else P) * 4)
            ptx.inst.add.u32(it_next, it_next, 1)

        # dCB tile
        g_out = gaddr(pdcb, (bcg * Q + i_glob) * Q + j_glob, 4)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * Q * 4 + nf * 32
                k = 4 * nf + 2 * half
                if HS == 1:
                    ptx.inst.st.global_.v2.f32(ptx.addr(g_out, off) if off else ptx.addr(g_out),
                                               [dcb[k], dcb[k + 1]])
                else:
                    ptx.inst.red.global_.add.f32(ptx.addr(g_out, off) if off else ptx.addr(g_out), dcb[k])
                    ptx.inst.red.global_.add.f32(ptx.addr(g_out, off + 4), dcb[k + 1])
        ptx.ret()

    params = ("dy", "x", "dt", "dA_cs", "CB", "dCB", "ddA", "ddt", "dD", "err")
    keep = dict(dD=has_dD, err=residual)
    fn = make_entry("dcb_bwd", params, [n for n in params if keep.get(n, True)], body)

    return kernel(
        in_specs=in_specs,
        out_specs=(),
        grid=(T * T, HS, Bz * NC * G),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
        raw_directives=[("maxntid", (THREADS, 1, 1)), ("minnctapersm", (min_ctas,))] if min_ctas else None,
    )(fn)

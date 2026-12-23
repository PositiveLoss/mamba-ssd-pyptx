"""Backward: dC and dB (one builder, ``mode`` = "C" or "B").

For one (batch b, chunk c, group g) and a 64-row x 64-column (n) tile,
looping over the heads h of the group:

mode "C" (rows i):
    acc_h      = dy_h[i, :] @ s_h                    (s_h = state entering the chunk, P x N)
    ddA_h[i]  += exp(a_i) C[i, :] . acc_h[i, :]
    dC        += exp(a_i) acc_h  ;   then  dC += dCB[i, :] @ B          (causal j-blocks)
mode "B" (rows t):
    acc_h      = x_h[t, :] @ Gn_h                    (Gn_h = dL/d state leaving the chunk)
    v_t        = B[t, :] . acc_h[t, :],   e_t = exp(min(a_last - a_t, 0))
    ddt_h[t]  += e_t v_t;   ddA_h[t] -= e_t dt_t v_t;   ddA_h[Q-1] += sum_t e_t dt_t v_t
    dB        += e_t dt_t acc_h  ;   then  dB += dCB[:, t]^T @ C        (i-blocks >= t-block)

dC / dB are written in fp32, (b, L, g, n). ``ddA`` / ``ddt`` are fp32
(b, h, c, Q) accumulators updated in place.
"""
from __future__ import annotations

from pyptx import Tile, kernel, ptx, reg, smem
from pyptx.types import b32, bf16, f32, pred, u32

from ._cache import cached_build
from ._lib import (
    LOG2E,
    WarpMma,
    bf16x2_to_f32,
    cp_async_tile,
    fimm,
    gaddr,
    ldsm_lane_offset,
    smem_stride,
    sreg,
    udiv,
    xor_sum,
    zero_fill,
)

THREADS = 128


@cached_build
def build_dbc_bwd(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int, *, mode: str,
                  min_ctas: int = 0):
    assert mode in ("B", "C")
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    HPG = H // G
    NPB = P // 64
    NB = N // 64
    T = Q // 64
    S = smem_stride(64)
    TILE = 64 * S
    UNR = 1 if NPB % 2 == 0 else (2 if HPG % 2 == 0 else 1)
    stages = 2 if (NPB * UNR) % 2 == 0 else 1
    SMEM = 2 * stages * TILE
    isB = mode == "B"

    # inputs: rows operand (dy | x), state operand (prev | Gn), own (C | B), other (B | C),
    #         dCB, dt, dA_cs, ddA, [ddt]
    in_specs = [Tile(Bz, L, H, P, bf16), Tile(Bz, NC, H, P, N, bf16), Tile(Bz, L, G, N, bf16),
                Tile(Bz, L, G, N, bf16), Tile(Bz, NC, G, Q, Q, f32), Tile(Bz, H, NC, Q, f32),
                Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32)]
    if isB:
        in_specs.append(Tile(Bz, H, NC, Q, f32))

    def body(rows_t, st_t, own, other, dCB, dt, dA_cs, ddA, ddt, out):
        ptrs = list(ptx.global_ptrs(*[t for t in (rows_t, st_t, own, other, dCB, dt, dA_cs, ddA, ddt, out)
                                      if t is not None]))
        prow, pst, pown, poth, pdcb, pdt, pcs, pdda = ptrs[:8]
        pddt = ptrs[8] if isB else None
        pout = ptrs[-1]

        nb = sreg(ptx.special.ctaid.x())
        tb = sreg(ptx.special.ctaid.y())          # row block of the chunk
        bcg = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        gid = lane >> 2
        tig = lane & 3
        bc = udiv(bcg, G)
        g = bcg - bc * G
        b = udiv(bc, NC)
        c = bc - b * NC
        h0 = g * HPG
        s0 = smem.base()

        r_loc = (warp << 4) + gid
        t_glob = (tb << 6) + r_loc                 # row within the chunk (and + 8)
        n_glob = (nb << 6) + (tig << 1)
        lrow = bc * Q + t_glob                     # row in the padded sequence (b*L + c*Q + t)

        # own-operand fragment (C for mode C, B for mode B), bf16 pairs
        ownv = reg.array(b32, 16)
        g_own = gaddr(pown, (lrow * G + g) * N + n_glob, 2)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * G * N * 2 + nf * 16
                ptx.inst.ld.global_.b32(ownv[2 * nf + half], ptx.addr(g_own, off) if off else ptx.addr(g_own))

        load_A = cp_async_tile(gaddr(prow, ((bc * Q + (tb << 6)) * H + h0) * P, 2), s0, rows=64,
                               row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        load_S = cp_async_tile(gaddr(pst, ((bc * H + h0) * P) * N + (nb << 6), 2), s0 + stages * TILE,
                               rows=64, row_bytes=128, g_row_bytes=N * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        a_addr = [s0 + ((warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk") + st * TILE)
                  for st in range(stages)]
        b_addr = [s0 + (ldsm_lane_offset(lane, S, "b_kn") + (stages + st) * TILE) for st in range(stages)]

        dtc0 = ((b * H + h0) * NC + c) * Q
        g_a = gaddr(pcs, dtc0 + t_glob, 4)
        g_dA = gaddr(pdda, dtc0 + t_glob, 4)
        if isB:
            g_d = gaddr(pdt, dtc0 + t_glob, 4)
            g_dt_out = gaddr(pddt, dtc0 + t_glob, 4)
            g_last = gaddr(pcs, dtc0 + (Q - 1), 4)
            g_dA_last = gaddr(pdda, dtc0 + (Q - 1), 4)

        mm = WarpMma(nfrag=8)
        tot = reg.array(f32, 32)
        zero_fill(tot)
        av = reg.array(f32, 2)
        dv = reg.array(f32, 2)
        sc = reg.array(f32, 2)
        rs = reg.array(f32, 2)
        last = reg.scalar(f32)
        tmp = reg.scalar(f32)
        lsum = reg.scalar(f32)
        lane_t0 = reg.scalar(pred)
        lane0 = reg.scalar(pred)
        ptx.inst.setp.eq.u32(lane_t0, tig, 0)
        ptx.inst.setp.eq.u32(lane0, lane, 0)
        it_next = reg.scalar(u32, init=1)
        have = reg.scalar(pred)
        NIT = HPG // UNR
        NI = UNR * NPB

        def issue(item: int, buf: int, p=None):
            u_h, pb = divmod(item, NPB)
            load_A(u_h * P * 2 + pb * 128, buf * TILE, pred=p)
            load_S((u_h * P + pb * 64) * N * 2, buf * TILE, pred=p)
            ptx.cp.async_.commit_group()

        def head_scalars(u_h: int):
            o = u_h * NC * Q * 4
            for r in range(2):
                ptx.inst.ld.global_.f32(av[r], ptx.addr(g_a, o + r * 32) if o + r * 32 else ptx.addr(g_a))
                if isB:
                    ptx.inst.ld.global_.f32(dv[r], ptx.addr(g_d, o + r * 32) if o + r * 32 else ptx.addr(g_d))
            if isB:
                ptx.inst.ld.global_.f32(last, ptx.addr(g_last, o) if o else ptx.addr(g_last))

        def head_epilogue(u_h: int):
            o = u_h * NC * Q * 4
            # row scale: mode C exp(a_i); mode B e_t (dt applied separately)
            for r in range(2):
                if isB:
                    ptx.inst.sub.f32(sc[r], last, av[r])
                    ptx.inst.min.f32(sc[r], sc[r], fimm(0.0))
                    ptx.inst.mul.f32(sc[r], sc[r], fimm(LOG2E))
                else:
                    ptx.inst.mul.f32(sc[r], av[r], fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(sc[r], sc[r])
            # row dots with the own operand
            zero_fill(rs)
            for nf in range(8):
                for half in range(2):
                    lo, hi = bf16x2_to_f32(ownv[2 * nf + half])
                    ptx.inst.fma.rn.f32(rs[half], lo, mm.acc[4 * nf + 2 * half], rs[half])
                    ptx.inst.fma.rn.f32(rs[half], hi, mm.acc[4 * nf + 2 * half + 1], rs[half])
            for r in range(2):
                xor_sum(rs[r], (1, 2))
            if not isB:
                for r in range(2):
                    ptx.inst.mul.f32(rs[r], rs[r], sc[r])
                    ptx.inst.red.global_.add.f32(ptx.addr(g_dA, o + r * 32) if o + r * 32 else ptx.addr(g_dA),
                                                 rs[r], pred=lane_t0)
            else:
                ptx.inst.mov.f32(lsum, fimm(0.0))
                for r in range(2):
                    ptx.inst.mul.f32(rs[r], rs[r], sc[r])                       # e v
                    ptx.inst.red.global_.add.f32(ptx.addr(g_dt_out, o + r * 32) if o + r * 32 else ptx.addr(g_dt_out),
                                                 rs[r], pred=lane_t0)
                    ptx.inst.mul.f32(tmp, rs[r], dv[r])                         # e dt v
                    ptx.inst.add.f32(lsum, lsum, tmp)
                    ptx.inst.neg.f32(tmp, tmp)
                    ptx.inst.red.global_.add.f32(ptx.addr(g_dA, o + r * 32) if o + r * 32 else ptx.addr(g_dA),
                                                 tmp, pred=lane_t0)
                # every lane of a row group holds the same lsum: sum over gid lanes, 1 lane per warp adds
                xor_sum(lsum, (4, 8, 16))
                ptx.inst.red.global_.add.f32(ptx.addr(g_dA_last, o) if o else ptx.addr(g_dA_last), lsum, pred=lane0)
                for r in range(2):
                    ptx.inst.mul.f32(sc[r], sc[r], dv[r])
            for nf in range(8):
                for q in range(4):
                    k = 4 * nf + q
                    ptx.inst.fma.rn.f32(tot[k], mm.acc[k], sc[q >> 1], tot[k])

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
                    issue(item + 1, 1 - buf, p=None if item + 1 < NI else have)
                    ptx.cp.async_.wait_group(1)
                else:
                    ptx.cp.async_.wait_group(0)
                ptx.bar.sync(0)
                mm.gemm(a_addr[buf], "a_mk", S, b_addr[buf], "b_kn", S, ksteps=4)
                ptx.bar.sync(0)
                if stages == 1:
                    issue(item + 1, 0, p=None if item + 1 < NI else have)
                if pb == NPB - 1:
                    head_epilogue(u_h)
            for ptr in (load_A.gptr,):
                ptx.inst.add.s64(ptr, ptr, UNR * P * 2)
            ptx.inst.add.s64(load_S.gptr, load_S.gptr, UNR * P * N * 2)
            ptrs_h = [g_a, g_dA] + ([g_d, g_dt_out, g_last, g_dA_last] if isB else [])
            for ptr in ptrs_h:
                ptx.inst.add.s64(ptr, ptr, UNR * NC * Q * 4)
            ptx.inst.add.u32(it_next, it_next, 1)
        ptx.cp.async_.wait_group(0)          # drain the (predicated-off) trailing copy group

        # ---------------- diagonal: dC += dCB @ B   |   dB += dCB^T @ C ----------------
        # dCB tile (f32 -> bf16 SMEM [i][j]); thread -> 4 consecutive cols, rows r_thr + 8 * pass
        q4 = (tid & 15) << 2
        r_thr = tid >> 4
        s_m = s0 + (r_thr * S + (q4 << 1))
        cbv = reg.array(f32, 32)
        pk = reg.array(b32, 2)
        load_O = cp_async_tile(gaddr(poth, ((bc * Q) * G + g) * N + (nb << 6), 2), s0 + TILE, rows=64,
                               row_bytes=128, g_row_bytes=G * N * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        if not isB:
            # rows i = tb block, cols j = kb block (kb <= tb)
            g_dcb = gaddr(pdcb, (bcg * Q + (tb << 6) + r_thr) * Q + q4, 4)
            a_d = s0 + ((warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk"))
        else:
            # rows i = kb block (kb >= tb), cols t = tb block
            g_dcb = gaddr(pdcb, (bcg * Q + r_thr) * Q + (tb << 6) + q4, 4)
            a_d = s0 + ((warp << 5) + ldsm_lane_offset(lane, S, "a_km"))
        b_d = s0 + (TILE + ldsm_lane_offset(lane, S, "b_kn"))
        zero_fill(mm.acc)
        for kb in range(T):
            cond = (kb <= tb) if not isB else (kb >= tb)
            with ptx.if_(cond):
                load_O(kb * 64 * G * N * 2, 0)
                ptx.cp.async_.commit_group()
                for pss in range(8):
                    if not isB:
                        off = pss * 8 * Q * 4 + kb * 256
                    else:
                        off = (kb * 64 + pss * 8) * Q * 4
                    ptx.inst.ld.global_.v4.f32([cbv[4 * pss + k] for k in range(4)],
                                               ptx.addr(g_dcb, off) if off else ptx.addr(g_dcb))
                for pss in range(8):
                    ptx.inst.cvt.rn.bf16x2.f32(pk[0], cbv[4 * pss + 1], cbv[4 * pss])
                    ptx.inst.cvt.rn.bf16x2.f32(pk[1], cbv[4 * pss + 3], cbv[4 * pss + 2])
                    so = pss * 8 * S
                    ptx.inst.st.shared.v2.b32(ptx.addr(s_m, so) if so else ptx.addr(s_m), [pk[0], pk[1]])
                ptx.cp.async_.wait_group(0)
                ptx.bar.sync(0)
                mm.gemm(a_d, "a_mk" if not isB else "a_km", S, b_d, "b_kn", S, ksteps=4)
                ptx.bar.sync(0)

        # out = per-head terms + diagonal part
        g_o = gaddr(pout, (lrow * G + g) * N + n_glob, 4)
        for nf in range(8):
            for half in range(2):
                k = 4 * nf + 2 * half
                ptx.inst.add.f32(tot[k], tot[k], mm.acc[k])
                ptx.inst.add.f32(tot[k + 1], tot[k + 1], mm.acc[k + 1])
                off = half * 8 * G * N * 4 + nf * 32
                ptx.inst.st.global_.v2.f32(ptx.addr(g_o, off) if off else ptx.addr(g_o), [tot[k], tot[k + 1]])
        ptx.ret()

    if isB:
        def dB_bwd(x, Gn, B, C, dCB, dt, dA_cs, ddA, ddt, dB):
            body(x, Gn, B, C, dCB, dt, dA_cs, ddA, ddt, dB)
        fn = dB_bwd
    else:
        def dC_bwd(dy, prev, C, B, dCB, dt, dA_cs, ddA, dC):
            body(dy, prev, C, B, dCB, dt, dA_cs, ddA, None, dC)
        fn = dC_bwd

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, L, G, N, f32),),
        grid=(NB, T, Bz * NC * G),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
        raw_directives=[("maxntid", (THREADS, 1, 1)), ("minnctapersm", (min_ctas,))] if min_ctas else None,
    )(fn)

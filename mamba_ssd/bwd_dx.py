"""Backward: dx.

    dx[j,p] = w_j (B_j @ Gn^T)[p]  +  sum_{i >= j} M[i,j] dy[i,p]  +  D_p dy[j,p]
    w_j     = exp(min(a_last - a_j, 0)) dt_j,   M[i,j] = CB[i,j] exp(min(a_i - a_j, 0)) dt_j

The transpose of :mod:`.chunk_scan`: one CTA computes a 64 (j) x 64 (p) tile
of one (batch, chunk, head). Part 1 is the chunk-state term (B rows against
Gn = dL/d state leaving the chunk, like chunk_scan's C @ states^T); part 2
walks the i-blocks at or below the diagonal, builds the M tile in SMEM as
bf16 [i][j] and feeds it to the tensor cores transposed (``ldmatrix.trans``)
against the dy rows of that block.

Defaults (RTX 3090): part 1 single-buffered (18 KB SMEM) with ptxas asked for
4 CTAs/SM. The kernel is latency-bound, so occupancy beats double-buffering
(209 -> 165 us at B4 L2048 H32 Q128).
"""
from __future__ import annotations

from pyptx import Tile, kernel, ptx, reg, smem
from pyptx.types import b32, bf16, f32, pred

from ._cache import cached_build
from ._lib import (
    LOG2E,
    WarpMma,
    bf16x2_to_f32,
    cp_async_tile,
    fimm,
    gaddr,
    ldsm_lane_offset,
    make_entry,
    smem_stride,
    sreg,
    udiv,
)

THREADS = 128


@cached_build
def build_dx_bwd(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int, *, has_D: bool,
                 stages: int = 1, min_ctas: int | None = None):
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    HPG = H // G
    NPB = P // 64
    NB = N // 64
    T = Q // 64
    S = smem_stride(64)
    TILE = 64 * S
    SF = 64 * 4 + 16
    assert stages in (1, 2)
    if min_ctas is None:
        min_ctas = 5 if Q == 256 and stages == 1 else 4
    SMEM = max(2 * stages * TILE, 2 * TILE, 64 * SF)

    in_specs = [Tile(Bz, L, H, P, bf16), Tile(Bz, L, G, N, bf16), Tile(Bz, NC, H, P, N, bf16),
                Tile(Bz, NC, G, Q, Q, f32), Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32)]
    if has_D:
        in_specs.append(Tile(H, P, f32))

    def body(dy, B, Gn, CB, dt, dA_cs, Dt, dx):
        ptrs = list(ptx.global_ptrs(*[t for t in (dy, B, Gn, CB, dt, dA_cs, Dt, dx) if t is not None]))
        pdy, pB, pGn, pcb, pdt, pcs = ptrs[:6]
        pD = ptrs[6] if Dt is not None else None
        pdx = ptrs[-1]

        h = sreg(ptx.special.ctaid.x())
        bx = sreg(ptx.special.ctaid.y())          # jb * NPB + pb
        bc = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        gid = lane >> 2
        jb = udiv(bx, NPB)
        pb = bx - jb * NPB
        b = udiv(bc, NC)
        c = bc - b * NC
        g = udiv(h, HPG)
        s0 = smem.base()
        dtc = ((b * H + h) * NC + c) * Q

        # epilogue operands up front: dy rows of block jb (coalesced layout), D
        e_row = tid >> 3
        e_ch = tid & 7
        e_elem = ((bc * Q + (jb << 6) + e_row) * H + h) * P + (pb << 6) + (e_ch << 3)
        e_pass = 16 * H * P * 2
        g_dx = gaddr(pdx, e_elem, 2)
        # row scale of part 1: w_j for this lane's two rows
        j0 = (jb << 6) + (warp << 4) + gid
        wj = reg.array(f32, 2)
        dtr = reg.array(f32, 2)
        last = reg.scalar(f32)
        ptx.inst.ld.global_.f32(last, ptx.addr(gaddr(pcs, dtc + (Q - 1), 4)))
        g_aj = gaddr(pcs, dtc + j0, 4)
        g_dj = gaddr(pdt, dtc + j0, 4)
        for r in range(2):
            ptx.inst.ld.global_.f32(wj[r], ptx.addr(g_aj, r * 32) if r else ptx.addr(g_aj))
            ptx.inst.ld.global_.f32(dtr[r], ptx.addr(g_dj, r * 32) if r else ptx.addr(g_dj))

        mm = WarpMma(nfrag=8)

        # ---------------- part 1: acc = B[j, :] @ Gn[p, :]^T ----------------
        load_B = cp_async_tile(gaddr(pB, ((bc * Q + (jb << 6)) * G + g) * N, 2), s0, rows=64,
                               row_bytes=128, g_row_bytes=G * N * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        load_G = cp_async_tile(gaddr(pGn, ((bc * H + h) * P + (pb << 6)) * N, 2), s0 + stages * TILE,
                               rows=64, row_bytes=128, g_row_bytes=N * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        a_lane = (warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk")
        a_addr = [s0 + (a_lane + s * TILE) for s in range(stages)]
        bnk = ldsm_lane_offset(lane, S, "b_nk")
        b_addr = [s0 + (bnk + (stages + s) * TILE) for s in range(stages)]
        load_B(0, 0)
        load_G(0, 0)
        ptx.cp.async_.commit_group()
        for kb in range(NB):
            st = kb & 1 if stages == 2 else 0
            if stages == 1:
                if kb > 0:                     # the previous GEMM is done (trailing bar.sync)
                    load_B(kb * 128, 0)
                    load_G(kb * 128, 0)
                    ptx.cp.async_.commit_group()
                ptx.cp.async_.wait_group(0)
            elif kb + 1 < NB:
                load_B((kb + 1) * 128, (1 - st) * TILE)
                load_G((kb + 1) * 128, (1 - st) * TILE)
                ptx.cp.async_.commit_group()
                ptx.cp.async_.wait_group(1)
            else:
                ptx.cp.async_.wait_group(0)
            ptx.bar.sync(0)
            mm.gemm(a_addr[st], "a_mk", S, b_addr[st], "b_nk", S, ksteps=4)
            ptx.bar.sync(0)
        for r in range(2):
            ptx.inst.sub.f32(wj[r], last, wj[r])
            ptx.inst.min.f32(wj[r], wj[r], fimm(0.0))
            ptx.inst.mul.f32(wj[r], wj[r], fimm(LOG2E))
            ptx.inst.ex2.approx.ftz.f32(wj[r], wj[r])
            ptx.inst.mul.f32(wj[r], wj[r], dtr[r])
        for nf in range(8):
            for q in range(4):
                ptx.inst.mul.f32(mm.acc[4 * nf + q], mm.acc[4 * nf + q], wj[q >> 1])

        # ---------------- part 2: acc += M[i, j]^T @ dy[i, p], i-blocks ib >= jb ----------------
        SM, SY = 0, TILE                                  # M tile [i][j] | dy tile [i][p]
        load_dy = cp_async_tile(gaddr(pdy, ((bc * Q) * H + h) * P + (pb << 6), 2), s0 + SY, rows=64,
                                row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                                nthreads=THREADS)
        akm = s0 + (SM + (warp << 5) + ldsm_lane_offset(lane, S, "a_km"))
        bkn = s0 + (SY + ldsm_lane_offset(lane, S, "b_kn"))
        q4 = (tid & 15) << 2                              # 4 consecutive j
        r_thr = tid >> 4                                  # rows i = r_thr + 8 * pass
        jcol = (jb << 6) + q4
        g_csj2 = gaddr(pcs, dtc + jcol, 4)
        g_dtj2 = gaddr(pdt, dtc + jcol, 4)
        g_csi = gaddr(pcs, dtc + r_thr, 4)
        g_cbj = gaddr(pcb, ((bc * G + g) * Q + r_thr) * Q + jcol, 4)     # + ib*64 rows per block
        s_m = s0 + (SM + r_thr * S + (q4 << 1))
        cbv = reg.array(f32, 32)
        csi_r = reg.array(f32, 8)
        csj = reg.array(f32, 4)
        dtj = reg.array(f32, 4)
        t = reg.scalar(f32)
        msk = reg.scalar(pred)
        pk = reg.array(b32, 2)
        ptx.inst.ld.global_.v4.f32([csj[k] for k in range(4)], ptx.addr(g_csj2))
        ptx.inst.ld.global_.v4.f32([dtj[k] for k in range(4)], ptx.addr(g_dtj2))
        # descending, so the diagonal block (ib == jb) runs last and its dy rows
        # (= this tile's rows) are still in SMEM for the D * dy epilogue term
        for ib in reversed(range(T)):
            with ptx.if_(jb <= ib):
                load_dy(ib * 64 * H * P * 2, 0)
                ptx.cp.async_.commit_group()
                for pss in range(8):
                    r_off = ib * 64 + pss * 8
                    ptx.inst.ld.global_.v4.f32([cbv[4 * pss + k] for k in range(4)],
                                               ptx.addr(g_cbj, r_off * Q * 4) if r_off else ptx.addr(g_cbj))
                    ptx.inst.ld.global_.f32(csi_r[pss], ptx.addr(g_csi, r_off * 4) if r_off else ptx.addr(g_csi))
                for pss in range(8):
                    r_off = ib * 64 + pss * 8
                    for k in range(4):
                        v = cbv[4 * pss + k]
                        ptx.inst.sub.f32(t, csi_r[pss], csj[k])
                        ptx.inst.min.f32(t, t, fimm(0.0))
                        ptx.inst.mul.f32(t, t, fimm(LOG2E))
                        ptx.inst.ex2.approx.ftz.f32(t, t)
                        ptx.inst.mul.f32(t, t, dtj[k])
                        ptx.inst.mul.f32(v, v, t)
                        ptx.inst.setp.gt.u32(msk, jcol + k, r_thr + r_off)     # j > i -> 0
                        ptx.selp(f32, v, fimm(0.0), v, msk)
                    ptx.inst.cvt.rn.bf16x2.f32(pk[0], cbv[4 * pss + 1], cbv[4 * pss])
                    ptx.inst.cvt.rn.bf16x2.f32(pk[1], cbv[4 * pss + 3], cbv[4 * pss + 2])
                    so = pss * 8 * S
                    ptx.inst.st.shared.v2.b32(ptx.addr(s_m, so) if so else ptx.addr(s_m), [pk[0], pk[1]])
                ptx.cp.async_.wait_group(0)
                ptx.bar.sync(0)
                mm.gemm(akm, "a_km", S, bkn, "b_kn", S, ksteps=4)
                ptx.bar.sync(0)

        # ---------------- epilogue: + D * dy, store bf16 (coalesced via SMEM) ----------------
        if Dt is not None:
            # D * dy in the fragment layout, dy rows of block jb still in SMEM
            g_Df = gaddr(pD, h * P + (pb << 6) + ((lane & 3) << 1), 4)
            dvf = reg.array(f32, 2)
            yr = reg.scalar(b32)
            y_frag = s0 + (SY + ((warp << 4) + gid) * S + ((lane & 3) << 2))
            for nf in range(8):
                ptx.inst.ld.global_.v2.f32([dvf[0], dvf[1]], ptx.addr(g_Df, nf * 32) if nf else ptx.addr(g_Df))
                for half in range(2):
                    off = half * 8 * S + nf * 16
                    ptx.inst.ld.shared.b32(yr, ptx.addr(y_frag, off) if off else ptx.addr(y_frag))
                    lo, hi = bf16x2_to_f32(yr)
                    a0 = mm.acc[4 * nf + 2 * half]
                    a1 = mm.acc[4 * nf + 2 * half + 1]
                    ptx.inst.fma.rn.f32(a0, lo, dvf[0], a0)
                    ptx.inst.fma.rn.f32(a1, hi, dvf[1], a1)
            ptx.bar.sync(0)
        f_addr = s0 + (((warp << 4) + gid) * SF + ((lane & 3) << 3))
        for nf in range(8):
            for half in range(2):
                off = half * 8 * SF + nf * 32
                ptx.inst.st.shared.v2.f32(ptx.addr(f_addr, off) if off else ptx.addr(f_addr),
                                          [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.bar.sync(0)
        r_addr = s0 + (e_row * SF + (e_ch << 5))
        y = reg.array(f32, 8)
        pko = reg.array(b32, 4)
        for pss in range(4):
            so = pss * 16 * SF
            ptx.inst.ld.shared.v4.f32([y[i] for i in range(4)], ptx.addr(r_addr, so) if so else ptx.addr(r_addr))
            ptx.inst.ld.shared.v4.f32([y[4 + i] for i in range(4)], ptx.addr(r_addr, so + 16))
            for i in range(4):
                ptx.inst.cvt.rn.bf16x2.f32(pko[i], y[2 * i + 1], y[2 * i])
            go = pss * e_pass
            ptx.inst.st.global_.v4.b32(ptx.addr(g_dx, go) if go else ptx.addr(g_dx), [pko[i] for i in range(4)])
        ptx.ret()

    params = ("dy", "B", "Gn", "CB", "dt", "dA_cs", "D", "dx")
    fn = make_entry("dx_bwd", params, [n for n in params if n != "D" or has_D], body)

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, L, H, P, bf16),),
        grid=(H, T * NPB, Bz * NC),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
        raw_directives=[("maxntid", (THREADS, 1, 1)), ("minnctapersm", (min_ctas,))] if min_ctas else None,
    )(fn)

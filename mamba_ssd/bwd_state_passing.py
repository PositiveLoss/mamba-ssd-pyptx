"""Backward of stages 3 + 4: the reverse state recurrence.

    G      = dfinal (or 0)
    for c = NC-1 .. 0:
        Gn[c]           = G                                   (bf16; dL/d state leaving chunk c)
        ddA[c, Q-1]    += exp(a_last) * <G, s_c>               (s_c = state entering chunk c)
        G               = exp(a_last) * G + dy_c^T @ (exp(a) * C_c)
    dinit  = G                                                 (f32)

Mirror image of :mod:`.chunk_state_passing`: one CTA owns a 64 (p) x 64 (n)
tile of one (batch, head), keeps G in the f32 ``mma`` accumulators and walks
the chunks backwards; the next chunk's dy (cp.async, double-buffered), C,
dA_cs and s_c are prefetched while the current GEMM runs. ``ddA`` is an
fp32 (b, h, c, Q) accumulator updated in place with ``red.global.add``.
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
    make_entry,
    smem_stride,
    sreg,
    udiv,
)

THREADS = 128


@cached_build
def build_state_passing_bwd(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int, *,
                            has_dfinal: bool, nt: int = 64, xb: int | None = None,
                            min_ctas: int | None = None, state_only: bool = False,
                            store_dinit: bool = True):
    """``nt``: n-width of a CTA's state tile (32 doubles the CTAs but re-reads dy more;
    slower on the shapes measured). ``xb``: dy buffers; ``min_ctas``: ptxas occupancy hint.

    state_only omits prev and the ddA dot product when only dx uses the states.
    store_dinit=False omits the final fp32 store and returns just Gn.

    Original defaults (RTX 3090): for Q >= 128 a single dy buffer and 2 CTAs/SM (the kernel is
    latency-bound and one 64 KB CTA per SM left it idle: 180 -> 161 us at B4 L2048 H32
    N128 Q128). At Q = 64 the double-buffered single-CTA layout stays faster.
    """
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    # Adjacent N tiles of the same head reuse dy.
    # Keep heads on grid.x for single tiles and very wide grids.
    tile_first = N > 64 and H <= 65535
    HPG = H // G
    assert nt in (32, 64) and N % nt == 0
    NT = nt                                  # n-width of a CTA's state tile
    NB = N // NT
    NFR = NT // 8                            # n8 fragments per warp
    S = smem_stride(64)                      # dy tile rows (64 p)
    SC = smem_stride(NT)                     # C tile / staging tile rows (NT n)
    TILE = Q * S
    CTILE = Q * SC
    if xb is None:
        xb = 1 if Q >= 128 else (2 if 2 * TILE + CTILE + 64 * SC <= 99 * 1024 else 1)
    if min_ctas is None:
        min_ctas = 2 if Q >= 128 else 0
    XB = xb
    SX, SB = 0, XB * TILE
    SP = SB + CTILE
    CPR = NT // 8                            # 16-byte chunks per C / staging row
    RPP = THREADS // CPR                     # rows per pass
    # For decaying states the largest exp(a) weights are at the start of
    # each chunk. Store the rounding residual for the first 32 rows when they fit.
    SR = SP + 64 * SC
    corrected_rows = 32 if SR + 32 * SC <= 99 * 1024 else 16
    SMEM = SR + corrected_rows * SC
    NP = Q // RPP                            # C-tile passes per thread
    SPP = 64 // RPP                          # staging-tile passes per thread

    in_specs = [Tile(Bz, L, G, N, bf16), Tile(Bz, L, H, P, bf16), Tile(Bz, H, NC, Q, f32)]
    if not state_only:
        in_specs.append(Tile(Bz, NC, H, P, N, bf16))
    if has_dfinal:
        in_specs.append(Tile(Bz, H, P, N, f32))
    if not state_only:
        in_specs.append(Tile(Bz, H, NC, Q, f32))                     # ddA accumulator (in place)

    def body(C, dy, dA_cs, prev, dfinal, ddA, Gn, dinit):
        tensors = [t for t in (C, dy, dA_cs, prev, dfinal, ddA, Gn, dinit) if t is not None]
        ptrs = iter(ptx.global_ptrs(*tensors))
        pC, pdy, pcs = next(ptrs), next(ptrs), next(ptrs)
        pprev = next(ptrs) if prev is not None else None
        pdf = next(ptrs) if dfinal is not None else None
        pdda = next(ptrs) if ddA is not None else None
        pGn = next(ptrs)
        pdinit = next(ptrs) if dinit is not None else None

        h = sreg(ptx.special.ctaid.y() if tile_first else ptx.special.ctaid.x())
        bx = sreg(ptx.special.ctaid.x() if tile_first else ptx.special.ctaid.y())
        b = sreg(ptx.special.ctaid.z())
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        gid = lane >> 2
        tig = lane & 3
        pb = udiv(bx, NB)
        nb = bx - pb * NB
        g = udiv(h, HPG)
        s0 = smem.base()

        mm = WarpMma(nfrag=NFR)
        p0 = (pb << 6) + (warp << 4) + gid
        frag_elem = (b * H + h) * P * N + p0 * N + nb * NT + (tig << 1)
        if dfinal is not None:
            g_df = gaddr(pdf, frag_elem, 4)
            for nf in range(NFR):
                for half in range(2):
                    off = half * 8 * N * 4 + nf * 32
                    ptx.inst.ld.global_.v2.f32([mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]],
                                               ptx.addr(g_df, off) if off else ptx.addr(g_df))

        # ---- streams start at the last chunk and step backwards ----
        cl = NC - 1
        load_dy = cp_async_tile(gaddr(pdy, ((b * L + cl * Q) * H + h) * P + (pb << 6), 2), s0 + SX,
                                rows=Q, row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                                nthreads=THREADS)
        row = tid >> (CPR.bit_length() - 1)
        chunk = tid & (CPR - 1)
        gC = gaddr(pC, ((b * L + cl * Q + row) * G + g) * N + nb * NT + (chunk << 3), 2)
        csc0 = (b * H + h) * NC * Q + cl * Q
        g_cs = gaddr(pcs, csc0 + row, 4)
        g_last = gaddr(pcs, csc0 + (Q - 1), 4)
        if not state_only:
            g_dda = gaddr(pdda, csc0 + (Q - 1), 4)
        s_C = s0 + (SB + row * SC + (chunk << 4))
        s_R = s0 + (SR + row * SC + (chunk << 4))
        st_elem = ((b * NC + cl) * H + h) * P * N + ((pb << 6) + row) * N + nb * NT + (chunk << 3)
        g_Gn = gaddr(pGn, st_elem, 2)
        # s_c in the mma fragment layout (the dot uses the f32 accumulators)
        if not state_only:
            g_prev = gaddr(pprev, ((b * NC + cl) * H + h) * P * N + p0 * N + nb * NT + (tig << 1), 2)
        s_P_rd = s0 + (SP + row * SC + (chunk << 4))
        s_P_wr = s0 + (SP + ((warp << 4) + gid) * SC + (tig << 2))

        a_lane = (warp << 5) + ldsm_lane_offset(lane, S, "a_km")
        a_addr = [s0 + (a_lane + SX + i * TILE) for i in range(XB)]
        b_addr = s0 + (SB + ldsm_lane_offset(lane, SC, "b_kn"))

        raw = [reg.array(b32, 4) for _ in range(NP)]
        csv = reg.array(f32, NP)
        sv = reg.array(b32, 2 * NFR)              # s_c, bf16 pairs in the fragment layout
        last = reg.scalar(f32)
        packed = reg.array(b32, 4)
        residual = reg.array(b32, 4)
        w = reg.scalar(f32)
        dec = reg.scalar(f32)
        pk = reg.scalar(b32)
        stv = reg.array(b32, 4)
        dot = reg.scalar(f32)
        c_next = reg.scalar(u32, init=1)
        have = reg.scalar(pred)
        lane0 = reg.scalar(pred)
        ptx.inst.setp.eq.u32(lane0, lane, 0)

        def load_regs(p=None):
            ptx.inst.ld.global_.f32(last, ptx.addr(g_last), pred=p)
            for pss in range(NP):
                r_off = pss * RPP
                ptx.inst.ld.global_.v4.b32([raw[pss][i] for i in range(4)],
                                           ptx.addr(gC, r_off * G * N * 2) if pss else ptx.addr(gC), pred=p)
                ptx.inst.ld.global_.f32(csv[pss], ptx.addr(g_cs, r_off * 4) if pss else ptx.addr(g_cs), pred=p)
            if not state_only:
                for nf in range(NFR):
                    for half in range(2):
                        go = half * 8 * N * 2 + nf * 16
                        ptx.inst.ld.global_.b32(sv[2 * nf + half], ptx.addr(g_prev, go) if go else ptx.addr(g_prev),
                                                pred=p)

        def advance_loads():
            ptx.inst.add.s64(load_dy.gptr, load_dy.gptr, -Q * H * P * 2)
            ptx.inst.add.s64(gC, gC, -Q * G * N * 2)
            for ptr in (g_cs, g_last):
                ptx.inst.add.s64(ptr, ptr, -Q * 4)
            if not state_only:
                ptx.inst.add.s64(g_prev, g_prev, -H * P * N * 2)

        load_dy(0, 0)
        ptx.cp.async_.commit_group()
        load_regs()
        advance_loads()

        def one_chunk(xb: int):
            ptx.inst.setp.lt.u32(have, c_next, NC)
            # (a) bf16(G) -> staging tile
            for nf in range(NFR):
                for half in range(2):
                    ptx.inst.cvt.rn.bf16x2.f32(pk, mm.acc[4 * nf + 2 * half + 1], mm.acc[4 * nf + 2 * half])
                    off = half * 8 * SC + nf * 16
                    ptx.inst.st.shared.b32(ptx.addr(s_P_wr, off) if off else ptx.addr(s_P_wr), pk)
            # (b) C tile scaled by exp(a_t)
            for pss in range(NP):
                ptx.inst.mul.f32(w, csv[pss], fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(w, w)
                for i in range(4):
                    lo, hi = bf16x2_to_f32(raw[pss][i])
                    ptx.inst.mul.f32(lo, lo, w)
                    ptx.inst.mul.f32(hi, hi, w)
                    ptx.inst.cvt.rn.bf16x2.f32(packed[i], hi, lo)
                    if pss * RPP < corrected_rows:
                        lq, hq = bf16x2_to_f32(packed[i])
                        ptx.inst.sub.f32(lo, lo, lq)
                        ptx.inst.sub.f32(hi, hi, hq)
                        ptx.inst.cvt.rn.bf16x2.f32(residual[i], hi, lo)
                if pss * RPP < corrected_rows:
                    addr = ptx.addr(s_R, pss * RPP * SC) if pss else ptx.addr(s_R)
                    ptx.inst.st.shared.v4.b32(addr, [residual[i] for i in range(4)],
                                              pred=row < corrected_rows if corrected_rows < RPP else None)
                r_off = pss * RPP
                ptx.inst.st.shared.v4.b32(ptx.addr(s_C, r_off * SC) if pss else ptx.addr(s_C),
                                          [packed[i] for i in range(4)])
            # (c) G *= exp(last)
            ptx.inst.mul.f32(dec, last, fimm(LOG2E))
            ptx.inst.ex2.approx.ftz.f32(dec, dec)
            for i in range(4 * NFR):
                ptx.inst.mul.f32(mm.acc[i], mm.acc[i], dec)
            if not state_only:
                # exp(last) <G, s_c>, on the (already scaled) f32 accumulators
                ptx.inst.mov.f32(dot, fimm(0.0))
                for nf in range(NFR):
                    for half in range(2):
                        sl, sh = bf16x2_to_f32(sv[2 * nf + half])
                        ptx.inst.fma.rn.f32(dot, mm.acc[4 * nf + 2 * half], sl, dot)
                        ptx.inst.fma.rn.f32(dot, mm.acc[4 * nf + 2 * half + 1], sh, dot)
                ptx.warp.reduce_sum(dot)
                ptx.inst.red.global_.add.f32(ptx.addr(g_dda), dot, pred=lane0)
            ptx.bar.sync(0)
            # (d) Gn[c] = staged bf16(G)
            for pss in range(SPP):
                so = pss * RPP * SC
                ptx.inst.ld.shared.v4.b32([stv[i] for i in range(4)],
                                          ptx.addr(s_P_rd, so) if so else ptx.addr(s_P_rd))
                go = pss * RPP * N * 2
                ptx.inst.st.global_.v4.b32(ptx.addr(g_Gn, go) if go else ptx.addr(g_Gn),
                                           [stv[i] for i in range(4)])
            # (e) prefetch chunk c-1 (sv / raw / csv / last are free now)
            if XB == 2:
                load_dy(0, (1 - xb) * TILE, pred=have)
                ptx.cp.async_.commit_group()
            load_regs(have)
            ptx.cp.async_.wait_group(1 if XB == 2 else 0)
            ptx.bar.sync(0)
            # (f) G += dy^T @ (exp(a) * C)
            mm.gemm(a_addr[xb], "a_km", S, b_addr, "b_kn", SC, ksteps=Q // 16)
            mm.gemm(a_addr[xb], "a_km", S, b_addr + (SR - SB), "b_kn", SC, ksteps=corrected_rows // 16)
            ptx.bar.sync(0)
            if XB == 1:
                load_dy(0, 0, pred=have)
                ptx.cp.async_.commit_group()
            advance_loads()
            ptx.inst.add.s64(g_Gn, g_Gn, -H * P * N * 2)
            if not state_only:
                ptx.inst.add.s64(g_dda, g_dda, -Q * 4)
            ptx.inst.add.u32(c_next, c_next, 1)

        if XB == 2:
            for _ in ptx.range_(0, NC // 2):
                one_chunk(0)
                one_chunk(1)
            if NC % 2:
                one_chunk(0)
        else:
            for _ in ptx.range_(0, NC):
                one_chunk(0)

        if store_dinit:
            g_di = gaddr(pdinit, frag_elem, 4)
            for nf in range(NFR):
                for half in range(2):
                    off = half * 8 * N * 4 + nf * 32
                    ptx.inst.st.global_.v2.f32(ptx.addr(g_di, off) if off else ptx.addr(g_di),
                                               [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.ret()

    params = ("C", "dy", "dA_cs", "prev", "dfinal", "ddA", "Gn", "dinit")
    keep = dict(prev=not state_only, dfinal=has_dfinal, ddA=not state_only, dinit=store_dinit)
    fn = make_entry("state_passing_bwd", params, [n for n in params if keep.get(n, True)], body)
    outputs = [Tile(Bz, NC, H, P, N, bf16)]
    if store_dinit:
        outputs.append(Tile(Bz, H, P, N, f32))

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=tuple(outputs),
        grid=((P // 64) * NB, H, Bz) if tile_first else (H, (P // 64) * NB, Bz),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
        raw_directives=[("maxntid", (THREADS, 1, 1)), ("minnctapersm", (min_ctas,))] if min_ctas else None,
    )(fn)

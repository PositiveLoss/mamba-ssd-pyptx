"""Stage 5 — ``chunk_scan_fwd``: the chunk outputs.

    y[i, p] = exp(dA_i) * sum_n C[i, n] * s_c[p, n]                         (inter-chunk)
            + sum_{j <= i} CB[i, j] * exp(min(dA_i - dA_j, 0)) * dt_j * x[j, p]   (intra-chunk)
            + D[h, p] * x[i, p]                                             (skip, optional)
    out     = y * silu(z[i, p])  (optional; ``store_out_x`` also returns ``out_x = y``)

Both matmuls accumulate into the *same* per-warp register tile: the
``C @ s_c^T`` GEMM runs first, its rows are scaled by ``exp(dA_i)`` in
registers, then the causal ``(L o CB) @ x`` GEMM keeps accumulating on
top. Nothing but ``out`` (and ``out_x``) is written back.

Operands, per CTA (4 warps, 64 rows i x 64 columns p, one (b, c, h)):

* ``C`` tile [i][n]           A operand, stored [m][k]  -> ldmatrix
* ``states`` tile [p][n]      B operand, stored [n][k]  -> ldmatrix
* ``L o CB`` tile [i][j]      A operand, stored [m][k]; built in registers:
                              f32 CB * decay * dt_j, causal mask, -> bf16
* ``x`` tile [j][p]           B operand, stored [k][n]  -> ldmatrix.trans

The dstate loop is a 2-stage ``cp.async`` pipeline over 64-wide blocks.
In the causal loop only the j-blocks with ``jb <= mb`` are visited (a
CTA-uniform branch), and the x copy of each block is in flight while the
CB block is being scaled.

``fuse_cb=True`` drops the CB input (B is passed instead):
each warp recomputes its 16 x 64 slice of ``C @ B^T`` with ``mma.sync``
and turns the f32 accumulator directly into the bf16 A fragment of the
second GEMM (the m16n8 C-fragment layout of two adjacent n8 tiles is the
m16k16 A-fragment layout), so CB never touches HBM.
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
    silu_,
    smem_stride,
    sreg,
    udiv,
    zero_fill,
)

THREADS = 128


@cached_build
def build_chunk_scan(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int, *,
                     has_D: bool, has_z: bool, fuse_cb: bool = False, stages: int | None = None,
                     store_out_x: bool = True, min_ctas: int | None = None,
                     _ablate: tuple = ()):
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    HPG = H // G
    NPB = P // 64
    NB = N // 64
    S = smem_stride(64)                       # 144-byte rows for every 64-wide tile
    TILE = 64 * S
    # stage s of the A ring at s * TILE, B ring at (2 + s) * TILE
    # Defaults (retuned on an RTX 3060): the unfused kernel is occupancy-bound, so
    # it runs single-buffered (18 KB SMEM) with ptxas asked for 4 CTAs/SM; the
    # fused kernel needs ~156 registers and keeps the 2-stage ring.
    if stages is None:
        stages = 2 if fuse_cb else 1
    if min_ctas is None:
        min_ctas = 0 if fuse_cb else 4
    assert stages in (1, 2) and not (fuse_cb and stages != 2)
    SMEM = 2 * stages * TILE
    SN = smem_stride(N)
    CB0 = 64 * SN                             # fused: end of the C (64 x N) tile
    if fuse_cb:
        # C tile | states ring (2 x TILE), later reused as B_j (64 x N) | x (TILE)
        SMEM = CB0 + max(2 * TILE, 64 * SN + TILE)
    SMEM = max(SMEM, 64 * (64 * 4 + 16))    # f32 epilogue staging tile

    in_specs = []
    if not fuse_cb:
        in_specs.append(Tile(Bz, NC, G, Q, Q, f32))
    else:
        in_specs.append(Tile(Bz, L, G, N, bf16))           # B
    in_specs += [Tile(Bz, L, H, P, bf16), Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32),
                 Tile(Bz, L, G, N, bf16), Tile(Bz, NC, H, P, N, bf16)]
    if has_D:
        in_specs.append(Tile(H, P, f32))
    if has_z:
        in_specs.append(Tile(Bz, L, H, P, bf16))
    has_out_x = has_z and store_out_x
    out_specs = [Tile(Bz, L, H, P, bf16)]
    if has_out_x:
        out_specs.append(Tile(Bz, L, H, P, bf16))

    def body(cb_or_B, x, dt, dA_cs, C, states, Dt, z, out, out_x):
        ptrs = ptx.global_ptrs(*[t for t in (cb_or_B, x, dt, dA_cs, C, states, Dt, z, out, out_x)
                                 if t is not None])
        it = iter(ptrs)
        p_cb, px, pdt, pcs, pC, pst = (next(it) for _ in range(6))
        pD = next(it) if Dt is not None else None
        pz = next(it) if z is not None else None
        pout = next(it)
        poutx = next(it) if out_x is not None else None

        # Heads vary fastest across the grid: CTAs that share a (b, c) CB block
        # and C tile are scheduled back to back, so those hit in L2 instead
        # of being re-fetched from DRAM once per head.
        h = sreg(ptx.special.ctaid.x())
        bx = sreg(ptx.special.ctaid.y())          # mb * NPB + pb
        bc = sreg(ptx.special.ctaid.z())          # b * NC + c
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        gid = lane >> 2
        tig = lane & 3
        mb = udiv(bx, NPB)
        pb = bx - mb * NPB
        b = udiv(bc, NC)
        c = bc - b * NC
        g = udiv(h, HPG)
        s0 = smem.base()
        dtc = ((b * H + h) * NC + c) * Q          # (b, h, c) row of dt / dA_cs

        # Per-lane accumulator rows inside the chunk: i0 = 64*mb + 16*warp + gid, i1 = i0 + 8.
        i0 = (mb << 6) + (warp << 4) + gid
        cs_i = reg.array(f32, 2)
        ptx.inst.ld.global_.f32(cs_i[0], ptx.addr(gaddr(pcs, dtc + i0, 4)))
        ptx.inst.ld.global_.f32(cs_i[1], ptx.addr(gaddr(pcs, dtc + i0 + 8, 4)))

        mm = WarpMma(nfrag=8)

        # ---- epilogue operands (x, z, D), loaded up front ----
        # The epilogue runs in a coalesced layout: thread -> row tid/8 + 16*pass,
        # 8 consecutive columns at 8*(tid%8); 16-byte global accesses only.
        # Loads are issued here, before any store to `out` (which ptxas must
        # assume may alias x / z), so their latency hides behind both GEMMs.
        e_row = tid >> 3
        e_ch = tid & 7
        e_elem = ((bc * Q + (mb << 6) + e_row) * H + h) * P + (pb << 6) + (e_ch << 3)
        e_pass = 16 * H * P * 2                               # bytes between passes
        g_out = gaddr(pout, e_elem, 2)
        g_ox = gaddr(poutx, e_elem, 2) if out_x is not None else None
        if z is not None:
            g_z = gaddr(pz, e_elem, 2)
            zv = reg.array(b32, 16)
            for pss in range(4):
                ptx.inst.ld.global_.v4.b32([zv[4 * pss + i] for i in range(4)],
                                           ptx.addr(g_z, pss * e_pass) if pss else ptx.addr(g_z))

        # ---------------- inter-chunk: acc = C[i, :] @ s_c[p, :]^T ----------------
        # Unfused SMEM: A ring (2 x TILE) at 0, B ring (2 x TILE) at 2*TILE.
        # Fused SMEM:   C rows 64 x N at 0 (kept for C @ B^T), states ring after it.
        c_row0 = (bc * Q + (mb << 6)) * G + g
        st_row0 = (bc * H + h) * P + (pb << 6)
        ring_b = stages * TILE if not fuse_cb else CB0
        load_S = cp_async_tile(gaddr(pst, st_row0 * N, 2), s0 + ring_b, rows=64, row_bytes=128,
                               g_row_bytes=N * 2, s_stride=S, tid=tid, nthreads=THREADS)
        bnk_lane = ldsm_lane_offset(lane, S, "b_nk")
        bnk_addr = [s0 + (bnk_lane + ring_b + s * TILE) for s in range(2)]
        if not fuse_cb:
            load_C = cp_async_tile(gaddr(pC, c_row0 * N, 2), s0, rows=64, row_bytes=128,
                                   g_row_bytes=G * N * 2, s_stride=S, tid=tid, nthreads=THREADS)
            a_lane = (warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk")
            a_addr = [s0 + (a_lane + s * TILE) for s in range(2)]
            load_C(0, 0)
        else:
            load_Cfull = cp_async_tile(gaddr(pC, c_row0 * N, 2), s0, rows=64, row_bytes=N * 2,
                                       g_row_bytes=G * N * 2, s_stride=SN, tid=tid, nthreads=THREADS)
            a_full = s0 + ((warp << 4) * SN + ldsm_lane_offset(lane, SN, "a_mk"))
            load_Cfull()
        load_S(0, 0)
        ptx.cp.async_.commit_group()
        for kb in range(NB if 'p1' not in _ablate else 0):
            st = kb & 1 if stages == 2 else 0
            if stages == 1 and kb > 0:          # previous mma is done (trailing bar.sync)
                if not fuse_cb:
                    load_C(kb * 128, 0)
                load_S(kb * 128, 0)
                ptx.cp.async_.commit_group()
            if stages == 2 and kb + 1 < NB:
                nst = (kb + 1) & 1
                if not fuse_cb:
                    load_C((kb + 1) * 128, nst * TILE)
                load_S((kb + 1) * 128, nst * TILE)
                ptx.cp.async_.commit_group()
                ptx.cp.async_.wait_group(1)
            else:
                ptx.cp.async_.wait_group(0)
            ptx.bar.sync(0)
            a_kb = a_addr[st] if not fuse_cb else (a_full + kb * 128 if kb else a_full)
            mm.gemm(a_kb, "a_mk", S if not fuse_cb else SN, bnk_addr[st], "b_nk", S, ksteps=4)
            ptx.bar.sync(0)

        # rows scaled by exp(dA_i)
        sc = reg.array(f32, 2)
        for r in range(2):
            ptx.inst.mul.f32(sc[r], cs_i[r], fimm(LOG2E))
            ptx.inst.ex2.approx.ftz.f32(sc[r], sc[r])
        for nf in range(8):
            for q in range(4):
                ptx.inst.mul.f32(mm.acc[4 * nf + q], mm.acc[4 * nf + q], sc[q >> 1])

        # ---------------- intra-chunk: acc += (L o CB)[i, j] @ x[j, p] ----------------
        x_row0 = (bc * Q * H + h) * P + (pb << 6)
        sx_off = stages * TILE if not fuse_cb else CB0 + 64 * SN
        load_X = cp_async_tile(gaddr(px, x_row0, 2), s0 + sx_off, rows=64, row_bytes=128,
                               g_row_bytes=H * P * 2, s_stride=S, tid=tid, nthreads=THREADS)
        bkn_addr = s0 + (sx_off + ldsm_lane_offset(lane, S, "b_kn"))

        if not fuse_cb:
            # CB tile goes global f32 -> registers (scale, mask) -> bf16 SMEM.
            # Thread -> 4 consecutive j at q = tid % 16, rows r = tid / 16 + 8 * pass.
            q4 = (tid & 15) << 2
            r_thr = tid >> 4
            cb_row0 = (bc * G + g) * Q + (mb << 6) + r_thr       # row i of CB[b, c, g]
            g_cb = gaddr(p_cb, cb_row0 * Q + q4, 4)
            g_csi = gaddr(pcs, dtc + (mb << 6) + r_thr, 4)
            s_cb = s0 + (r_thr * S + (q4 << 1))
            i_thr = (mb << 6) + r_thr
            cbv = reg.array(f32, 32)
            csj = reg.array(f32, 4)
            dtj = reg.array(f32, 4)
            csi_r = reg.array(f32, 8)
            t = reg.scalar(f32)
            msk = reg.scalar(pred)
            pk = reg.array(b32, 2)

            for jb in range(Q // 64 if 'p2' not in _ablate else 0):
                # Only blocks with jb <= mb contribute (CTA-uniform branch).
                with ptx.if_(mb >= jb):
                    load_X(jb * 64 * H * P * 2, 0)
                    ptx.cp.async_.commit_group()
                    ptx.inst.ld.global_.v4.f32([csj[k] for k in range(4)],
                                               ptx.addr(gaddr(pcs, dtc + jb * 64 + q4, 4)))
                    ptx.inst.ld.global_.v4.f32([dtj[k] for k in range(4)],
                                               ptx.addr(gaddr(pdt, dtc + jb * 64 + q4, 4)))
                    j_thr = q4 + jb * 64
                    # all 8 passes' loads first (memory-level parallelism), then math
                    for pss in range(8 if 'p2ld' not in _ablate else 0):
                        r_off = pss * 8
                        ptx.inst.ld.global_.v4.f32([cbv[4 * pss + k] for k in range(4)],
                                                   ptx.addr(g_cb, r_off * Q * 4 + jb * 256))
                        ptx.inst.ld.global_.f32(csi_r[pss], ptx.addr(g_csi, r_off * 4) if r_off else ptx.addr(g_csi))
                    for pss in range(8 if 'p2cb' not in _ablate else 0):
                        r_off = pss * 8
                        for k in range(4):
                            v = cbv[4 * pss + k]
                            ptx.inst.sub.f32(t, csi_r[pss], csj[k])
                            ptx.inst.min.f32(t, t, fimm(0.0))
                            ptx.inst.mul.f32(t, t, fimm(LOG2E))
                            ptx.inst.ex2.approx.ftz.f32(t, t)
                            ptx.inst.mul.f32(t, t, dtj[k])
                            ptx.inst.mul.f32(v, v, t)
                            # causal mask: j > i -> 0
                            ptx.inst.setp.gt.u32(msk, j_thr + k, i_thr + r_off)
                            ptx.selp(f32, v, fimm(0.0), v, msk)
                        ptx.inst.cvt.rn.bf16x2.f32(pk[0], cbv[4 * pss + 1], cbv[4 * pss])
                        ptx.inst.cvt.rn.bf16x2.f32(pk[1], cbv[4 * pss + 3], cbv[4 * pss + 2])
                        ptx.inst.st.shared.v2.b32(ptx.addr(s_cb, r_off * S) if r_off else ptx.addr(s_cb),
                                                  [pk[0], pk[1]])
                    ptx.cp.async_.wait_group(0)
                    ptx.bar.sync(0)
                    if "p2mma" not in _ablate:
                        mm.gemm(a_addr[0], "a_mk", S, bkn_addr, "b_kn", S, ksteps=4)
                    ptx.bar.sync(0)
        else:
            # CB recomputed per warp with mma.sync; the f32 C-fragments of two
            # adjacent n8 tiles are exactly an m16k16 A fragment, so the
            # decay / dt / mask are applied in registers and packed to bf16.
            load_Bj = cp_async_tile(gaddr(p_cb, (bc * Q * G + g) * N, 2), s0 + CB0, rows=64,
                                    row_bytes=N * 2, g_row_bytes=G * N * 2, s_stride=SN,
                                    tid=tid, nthreads=THREADS)
            bj_addr = s0 + (CB0 + ldsm_lane_offset(lane, SN, "b_nk"))
            cbm = WarpMma(nfrag=8)
            csj = reg.array(f32, 16)
            dtj = reg.array(f32, 16)
            afr = [reg.array(b32, 4) for _ in range(4)]
            t = reg.scalar(f32)
            msk = reg.scalar(pred)
            d_rel = reg.scalar(u32)                       # i0 - 2*tig  (signed compare)
            ptx.inst.sub.s32(d_rel, i0, tig << 1)
            g_j = gaddr(pcs, dtc + (tig << 1), 4)
            g_dtj = gaddr(pdt, dtc + (tig << 1), 4)

            for jb in range(Q // 64):
                with ptx.if_(mb >= jb):
                    load_Bj(jb * 64 * G * N * 2, 0)
                    load_X(jb * 64 * H * P * 2, 0)
                    ptx.cp.async_.commit_group()
                    for nf in range(8):
                        o = (jb * 64 + nf * 8) * 4
                        ptx.inst.ld.global_.v2.f32([csj[2 * nf], csj[2 * nf + 1]],
                                                   ptx.addr(g_j, o) if o else ptx.addr(g_j))
                        ptx.inst.ld.global_.v2.f32([dtj[2 * nf], dtj[2 * nf + 1]],
                                                   ptx.addr(g_dtj, o) if o else ptx.addr(g_dtj))
                    zero_fill(cbm.acc)
                    ptx.cp.async_.wait_group(0)
                    ptx.bar.sync(0)
                    cbm.gemm(a_full, "a_mk", SN, bj_addr, "b_nk", SN, ksteps=N // 16)
                    for nf in range(8):
                        for r in range(2):
                            for e in range(2):
                                v = cbm.acc[4 * nf + 2 * r + e]
                                ptx.inst.sub.f32(t, cs_i[r], csj[2 * nf + e])
                                ptx.inst.min.f32(t, t, fimm(0.0))
                                ptx.inst.mul.f32(t, t, fimm(LOG2E))
                                ptx.inst.ex2.approx.ftz.f32(t, t)
                                ptx.inst.mul.f32(t, t, dtj[2 * nf + e])
                                ptx.inst.mul.f32(v, v, t)
                                # j > i  <=>  i0 - 2*tig < jb*64 + 8*nf + e - 8*r
                                ptx.inst.setp.lt.s32(msk, d_rel, jb * 64 + 8 * nf + e - 8 * r)
                                ptx.selp(f32, v, fimm(0.0), v, msk)
                            ptx.inst.cvt.rn.bf16x2.f32(afr[nf >> 1][2 * (nf & 1) + r],
                                                       cbm.acc[4 * nf + 2 * r + 1],
                                                       cbm.acc[4 * nf + 2 * r])
                    mm.gemm_areg(afr, bkn_addr, "b_kn", S, ksteps=range(4))
                    ptx.bar.sync(0)

        # ---------------- epilogue: + D * x, gate, store bf16 ----------------
        # 0) + D * x in the fragment layout. The last causal block (jb == mb)
        #    left exactly these rows of x in SMEM, so x is not re-read from
        #    global memory.
        if Dt is not None:
            g_Df = gaddr(pD, h * P + (pb << 6) + (tig << 1), 4)
            dvf = reg.array(f32, 2)
            xr = reg.scalar(b32)
            x_frag = s0 + (sx_off + ((warp << 4) + gid) * S + (tig << 2))
            for nf in range(8):
                ptx.inst.ld.global_.v2.f32([dvf[0], dvf[1]], ptx.addr(g_Df, nf * 32) if nf else ptx.addr(g_Df))
                for half in range(2):
                    off = half * 8 * S + nf * 16
                    ptx.inst.ld.shared.b32(xr, ptx.addr(x_frag, off) if off else ptx.addr(x_frag))
                    xl, xh = bf16x2_to_f32(xr)
                    a0 = mm.acc[4 * nf + 2 * half]
                    a1 = mm.acc[4 * nf + 2 * half + 1]
                    ptx.inst.fma.rn.f32(a0, xl, dvf[0], a0)
                    ptx.inst.fma.rn.f32(a1, xh, dvf[1], a1)
        # 1) fragments -> f32 SMEM tile [64][64] (operand buffers are free now)
        SF = 64 * 4 + 16
        ptx.bar.sync(0)
        f_addr = s0 + (((warp << 4) + gid) * SF + (tig << 3))
        for nf in range(8):
            for half in range(2):
                off = half * 8 * SF + nf * 32
                ptx.inst.st.shared.v2.f32(ptx.addr(f_addr, off) if off else ptx.addr(f_addr),
                                          [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.bar.sync(0)
        # 2) coalesced: 8 consecutive outputs per thread per pass
        r_addr = s0 + (e_row * SF + (e_ch << 5))
        y = reg.array(f32, 8)
        pk = reg.array(b32, 4)
        for pss in range(4):
            so = pss * 16 * SF
            ptx.inst.ld.shared.v4.f32([y[i] for i in range(4)], ptx.addr(r_addr, so) if so else ptx.addr(r_addr))
            ptx.inst.ld.shared.v4.f32([y[4 + i] for i in range(4)], ptx.addr(r_addr, so + 16))
            go = pss * e_pass
            if z is not None:
                if out_x is not None:
                    for i in range(4):
                        ptx.inst.cvt.rn.bf16x2.f32(pk[i], y[2 * i + 1], y[2 * i])
                    ptx.inst.st.global_.v4.b32(ptx.addr(g_ox, go) if go else ptx.addr(g_ox),
                                               [pk[i] for i in range(4)])
                for i in range(4):
                    zl, zh = bf16x2_to_f32(zv[4 * pss + i])
                    silu_(zl, zl)
                    silu_(zh, zh)
                    ptx.inst.mul.f32(y[2 * i], y[2 * i], zl)
                    ptx.inst.mul.f32(y[2 * i + 1], y[2 * i + 1], zh)
            for i in range(4):
                ptx.inst.cvt.rn.bf16x2.f32(pk[i], y[2 * i + 1], y[2 * i])
            ptx.inst.st.global_.v4.b32(ptx.addr(g_out, go) if go else ptx.addr(g_out), [pk[i] for i in range(4)])
        ptx.ret()

    first = "B" if fuse_cb else "cb"
    names = [first, "x", "dt", "dA_cs", "C", "states"] + (["D"] if has_D else []) + (["z"] if has_z else []) \
        + ["out"] + (["out_x"] if has_out_x else [])
    fn = _make_entry("chunk_scan_fused_fwd" if fuse_cb else "chunk_scan_fwd", names, body)
    return kernel(
        in_specs=tuple(in_specs),
        out_specs=tuple(out_specs),
        grid=(H, (Q // 64) * NPB, Bz * NC),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
        # min_ctas > 0 asks ptxas to fit that many CTAs per SM (it caps the
        # registers); the hint is only honoured together with .maxntid.
        raw_directives=[("maxntid", (THREADS, 1, 1)), ("minnctapersm", (min_ctas,))] if min_ctas else None,
    )(fn)


def _make_entry(name, names, body):
    """Build a function with one positional parameter per tensor.

    pyptx binds tensors to the entry's positional parameters by name, so
    each optional-input combination needs its own signature.
    """
    src = f"def {name}({', '.join(names)}):\n"

    def opt(n):
        return n if n in names else "None"

    src += (f"    _body({names[0]}, x, dt, dA_cs, C, states, {opt('D')}, {opt('z')}, out, "
            f"{opt('out_x')})\n")
    ns = {"_body": body}
    exec(src, ns)
    return ns[name]

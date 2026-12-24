"""Stages 3 + 4 fused — ``chunk_state_fwd`` and ``state_passing_fwd`` in one kernel.

    s_0      = initial_states (or 0)
    prev[c]  = s_c                                        (bf16, what chunk_scan consumes)
    s_{c+1}  = exp(dA_cumsum[c, Q-1]) * s_c + h_c
    h_c[p,n] = sum_t x[cQ+t, p] * exp(min(dA[c,Q-1] - dA[c,t], 0)) * dt[c,t] * B[cQ+t, n]
    final    = s_NC                                       (f32)

The unfused pipeline writes every chunk state h_c in f32 (stage 3) only to
read it back (stage 4); for typical shapes that round trip is most of both
kernels' traffic. Here one CTA owns a 64 (p) x 64 (n) tile of one
(batch, head) and walks the chunks in order. The running state s lives in
the warps' f32 ``mma`` accumulators: each chunk it is

    1. written out as bf16 (prev[c]) through a small SMEM staging tile so
       the global stores are 16-byte and coalesced,
    2. scaled in registers by exp(dA_last),
    3. accumulated onto by the chunk-state GEMM x^T @ (w * B), whose
       operands are staged exactly like in :mod:`.chunk_state`.

The grid has only Bz * H * (P/64) * (N/64) CTAs, so this pays off when that
is a few times the SM count; ``ssd_forward`` falls back to the two separate
kernels otherwise.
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
def build_chunk_state_passing(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int, *,
                              has_init: bool):
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    # Adjacent N tiles of the same head reuse x.
    # Keep heads on grid.x for single tiles and very wide grids.
    tile_first = N > 64 and H <= 65535
    HPG = H // G
    NB = N // 64
    S = smem_stride(64)                      # 144-byte padded rows
    TILE = Q * S
    # At Q=128 a single x buffer leaves space for a second CTA on sm_86.
    XB = 1 if Q == 128 and tile_first else (2 if 3 * TILE + 64 * S <= 99 * 1024 else 1)
    SX, SB = 0, XB * TILE
    SP = SB + TILE
    SMEM = SP + 64 * S
    NP = Q // 16                             # B-tile passes per thread

    in_specs = [Tile(Bz, L, G, N, bf16), Tile(Bz, L, H, P, bf16),
                Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32)]
    if has_init:
        in_specs.append(Tile(Bz, H, P, N, f32))

    def body(B, x, dt, dA_cs, init, prev, final):
        tensors = [t for t in (B, x, dt, dA_cs, init, prev, final) if t is not None]
        ptrs = list(ptx.global_ptrs(*tensors))
        pB, px, pdt, pcs = ptrs[:4]
        pinit = ptrs[4] if init is not None else None
        pprev, pfin = ptrs[-2:]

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

        # ---- running state s in the mma accumulators (warp: 16 p rows x 64 n) ----
        mm = WarpMma(nfrag=8)
        p0 = (pb << 6) + (warp << 4) + gid
        frag_elem = (b * H + h) * P * N + p0 * N + (nb << 6) + (tig << 1)
        if init is not None:
            g_init = gaddr(pinit, frag_elem, 4)
            for nf in range(8):
                for half in range(2):
                    off = half * 8 * N * 4 + nf * 32
                    ptx.inst.ld.global_.v2.f32([mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]],
                                               ptx.addr(g_init, off) if off else ptx.addr(g_init))

        # ---- per-thread streams; the load pointers always point at the next chunk to load ----
        load_x = cp_async_tile(gaddr(px, (b * L * H + h) * P + (pb << 6), 2), s0 + SX, rows=Q,
                               row_bytes=128, g_row_bytes=H * P * 2, s_stride=S, tid=tid,
                               nthreads=THREADS)
        row = tid >> 3
        chunk = tid & 7
        gB = gaddr(pB, ((b * L + row) * G + g) * N + (nb << 6) + (chunk << 3), 2)
        dtc0 = (b * H + h) * NC * Q              # (b, h, c=0) row of dt / dA_cs
        g_dt = gaddr(pdt, dtc0 + row, 4)
        g_cs = gaddr(pcs, dtc0 + row, 4)
        g_last = gaddr(pcs, dtc0 + (Q - 1), 4)
        s_B = s0 + (SB + row * S + (chunk << 4))
        # prev[c] coalesced store stream: row r = tid/8 + 16*pass, 16 bytes at 16*(tid%8)
        g_prev = gaddr(pprev, (b * NC * H + h) * P * N + ((pb << 6) + row) * N + (nb << 6) + (chunk << 3), 2)
        s_P_rd = s0 + (SP + row * S + (chunk << 4))
        s_P_wr = s0 + (SP + ((warp << 4) + gid) * S + (tig << 2))

        a_lane = (warp << 5) + ldsm_lane_offset(lane, S, "a_km")
        a_addr = [s0 + (a_lane + SX + xb * TILE) for xb in range(XB)]
        b_addr = s0 + (SB + ldsm_lane_offset(lane, S, "b_kn"))

        raw = [reg.array(b32, 4) for _ in range(NP)]
        dtv = reg.array(f32, NP)
        csv = reg.array(f32, NP)
        last = reg.scalar(f32)
        packed = reg.array(b32, 4)
        w = reg.scalar(f32)
        dec = reg.scalar(f32)
        pk = reg.scalar(b32)
        stv = reg.array(b32, 4)
        c_next = reg.scalar(u32, init=1)
        have = reg.scalar(pred)

        def load_regs(p=None):
            """Next chunk's B rows, dt, dA_cs (and dA_cs[Q-1]) into registers."""
            ptx.inst.ld.global_.f32(last, ptx.addr(g_last), pred=p)
            for pss in range(NP):
                r_off = pss * 16
                ptx.inst.ld.global_.v4.b32([raw[pss][i] for i in range(4)],
                                           ptx.addr(gB, r_off * G * N * 2) if pss else ptx.addr(gB), pred=p)
                ptx.inst.ld.global_.f32(dtv[pss], ptx.addr(g_dt, r_off * 4) if pss else ptx.addr(g_dt), pred=p)
                ptx.inst.ld.global_.f32(csv[pss], ptx.addr(g_cs, r_off * 4) if pss else ptx.addr(g_cs), pred=p)

        def advance_loads():
            ptx.inst.add.s64(load_x.gptr, load_x.gptr, Q * H * P * 2)
            ptx.inst.add.s64(gB, gB, Q * G * N * 2)
            for ptr in (g_dt, g_cs, g_last):
                ptx.inst.add.s64(ptr, ptr, Q * 4)

        # prologue: chunk 0
        load_x(0, 0)
        ptx.cp.async_.commit_group()
        load_regs()
        advance_loads()

        def one_chunk(xb: int):
            """Process the chunk whose x tile is in buffer ``xb``; prefetch the next one."""
            ptx.inst.setp.lt.u32(have, c_next, NC)
            # (a) bf16(s) -> staging tile (before s is touched this chunk)
            for nf in range(8):
                for half in range(2):
                    ptx.inst.cvt.rn.bf16x2.f32(pk, mm.acc[4 * nf + 2 * half + 1], mm.acc[4 * nf + 2 * half])
                    off = half * 8 * S + nf * 16
                    ptx.inst.st.shared.b32(ptx.addr(s_P_wr, off) if off else ptx.addr(s_P_wr), pk)
            # (b) B tile scaled by w[t] = exp(min(last - dA_t, 0)) * dt_t, from registers
            for pss in range(NP):
                ptx.inst.sub.f32(w, last, csv[pss])
                ptx.inst.min.f32(w, w, fimm(0.0))
                ptx.inst.mul.f32(w, w, fimm(LOG2E))
                ptx.inst.ex2.approx.ftz.f32(w, w)
                ptx.inst.mul.f32(w, w, dtv[pss])
                for i in range(4):
                    lo, hi = bf16x2_to_f32(raw[pss][i])
                    ptx.inst.mul.f32(lo, lo, w)
                    ptx.inst.mul.f32(hi, hi, w)
                    ptx.inst.cvt.rn.bf16x2.f32(packed[i], hi, lo)
                r_off = pss * 16
                ptx.inst.st.shared.v4.b32(ptx.addr(s_B, r_off * S) if pss else ptx.addr(s_B),
                                          [packed[i] for i in range(4)])
            # (c) s *= exp(last)
            ptx.inst.mul.f32(dec, last, fimm(LOG2E))
            ptx.inst.ex2.approx.ftz.f32(dec, dec)
            for i in range(32):
                ptx.inst.mul.f32(mm.acc[i], mm.acc[i], dec)
            # (d) prefetch chunk c+1 (registers now free; x into the other buffer)
            if XB == 2:
                load_x(0, (1 - xb) * TILE, pred=have)
                ptx.cp.async_.commit_group()
            load_regs(have)
            ptx.cp.async_.wait_group(1 if XB == 2 else 0)
            ptx.bar.sync(0)
            # (e) prev[c] = staged bf16(s): coalesced 16-byte stores
            for pss in range(4):
                so = pss * 16 * S
                ptx.inst.ld.shared.v4.b32([stv[i] for i in range(4)],
                                          ptx.addr(s_P_rd, so) if so else ptx.addr(s_P_rd))
                go = pss * 16 * N * 2
                ptx.inst.st.global_.v4.b32(ptx.addr(g_prev, go) if go else ptx.addr(g_prev),
                                           [stv[i] for i in range(4)])
            # (f) s += x^T @ (w * B)
            mm.gemm(a_addr[xb], "a_km", S, b_addr, "b_kn", S, ksteps=NP)
            ptx.bar.sync(0)
            if XB == 1:
                load_x(0, 0, pred=have)
                ptx.cp.async_.commit_group()
            advance_loads()
            ptx.inst.add.s64(g_prev, g_prev, H * P * N * 2)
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

        # ---- final state (f32) ----
        g_fin = gaddr(pfin, frag_elem, 4)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * N * 4 + nf * 32
                ptx.inst.st.global_.v2.f32(ptx.addr(g_fin, off) if off else ptx.addr(g_fin),
                                           [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.ret()

    params = ("B", "x", "dt", "dA_cs", "init", "prev", "final")
    fn = make_entry("chunk_state_passing_fwd", params, [n for n in params if n != "init" or has_init], body)

    return kernel(
        in_specs=tuple(in_specs),
        out_specs=(Tile(Bz, NC, H, P, N, bf16), Tile(Bz, H, P, N, f32)),
        grid=((P // 64) * NB, H, Bz) if tile_first else (H, (P // 64) * NB, Bz),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
    )(fn)

"""Stage 3 — ``chunk_state_fwd``: each chunk's end state.

    states[b, c, h, p, n] = sum_t x[b, cQ+t, h, p] * w[t] * B[b, cQ+t, g(h), n]
    w[t] = exp(min(dA_cumsum[Q-1] - dA_cumsum[t], 0)) * dt[t]

A GEMM with M = headdim (p), N = dstate (n), K = Q (t). In memory both
operands have t as the *outer* dim, so both are fed to ``mma`` through
``ldmatrix.trans``: x is the A operand stored [k][m], B is the B operand
stored [k][n].

The decay weight is fused in registers: the B tile does not go through
``cp.async`` but through ``ld.global.v4`` -> unpack bf16 -> multiply by
``w[t]`` in f32 -> round to bf16 -> ``st.shared.v4``. (That matches the
Triton kernel, which also rounds the scaled operand to the input dtype
before ``tl.dot``.) The x tile is a plain ``cp.async`` copy and lands
while the B tile is being scaled.

CTA = 4 warps = a 64 (p) x 64 (n) tile of one (batch, chunk, head); warp
``w`` owns p rows ``16w .. 16w + 15``. The whole Q-long K extent is staged
at once (Q <= 256 keeps that under 74 KB).
"""
from __future__ import annotations

from pyptx import Tile, kernel, ptx, reg, smem
from pyptx.types import b32, bf16, f32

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
)

THREADS = 128


@cached_build
def build_chunk_state(Bz: int, L: int, H: int, P: int, G: int, N: int, Q: int):
    assert Q % 64 == 0 and L % Q == 0 and P % 64 == 0 and N % 64 == 0 and H % G == 0
    NC = L // Q
    HPG = H // G
    NB = N // 64
    S = smem_stride(64)                      # 144-byte padded rows
    TILE = Q * S
    SMEM = 2 * TILE

    def chunk_state_fwd(B, x, dt, dA_cs, states):
        pB, px, pdt, pcs, pst = ptx.global_ptrs(B, x, dt, dA_cs, states)
        # heads fastest: CTAs sharing a B tile run back to back (L2 reuse)
        h = sreg(ptx.special.ctaid.x())
        bx = sreg(ptx.special.ctaid.y())         # pb * NB + nb
        bc = sreg(ptx.special.ctaid.z())         # b * NC + c
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        pb = udiv(bx, NB)
        nb = bx - pb * NB
        b = udiv(bc, NC)
        c = bc - b * NC
        g = udiv(h, HPG)

        s0 = smem.base()
        sx = s0
        sB = s0 + TILE

        # x tile [t][p] (64 p columns) -> cp.async.
        x_row0 = (bc * Q * H + h) * P + (pb << 6)
        load_x = cp_async_tile(gaddr(px, x_row0, 2), sx, rows=Q, row_bytes=128,
                               g_row_bytes=H * P * 2, s_stride=S, tid=tid, nthreads=THREADS)
        load_x()
        ptx.cp.async_.commit_group()

        # B tile [t][n] scaled by w[t] on the way in.
        # Thread -> (row t = tid/8 + 16*pass, 8 bf16 at column 8*(tid%8)).
        dtc = ((b * H + h) * NC + c) * Q         # start of this (b, h, c) in dt / dA_cs
        last = reg.scalar(f32)
        ptx.inst.ld.global_.f32(last, ptx.addr(gaddr(pcs, dtc + (Q - 1), 4)))
        row = tid >> 3
        chunk = tid & 7
        gB = gaddr(pB, ((bc * Q + row) * G + g) * N + (nb << 6) + (chunk << 3), 2)
        g_dt = gaddr(pdt, dtc + row, 4)
        g_cs = gaddr(pcs, dtc + row, 4)
        s_thr = sB + (row * S + (chunk << 4))
        raw = reg.array(b32, 4)
        dt_t = reg.scalar(f32)
        cs_t = reg.scalar(f32)
        w = reg.scalar(f32)
        packed = reg.array(b32, 4)
        for pss in range(Q // 16):
            r_off = pss * 16
            ptx.inst.ld.global_.v4.b32([raw[i] for i in range(4)],
                                       ptx.addr(gB, r_off * G * N * 2) if pss else ptx.addr(gB))
            ptx.inst.ld.global_.f32(dt_t, ptx.addr(g_dt, r_off * 4) if pss else ptx.addr(g_dt))
            ptx.inst.ld.global_.f32(cs_t, ptx.addr(g_cs, r_off * 4) if pss else ptx.addr(g_cs))
            ptx.inst.sub.f32(w, last, cs_t)
            ptx.inst.min.f32(w, w, fimm(0.0))
            ptx.inst.mul.f32(w, w, fimm(LOG2E))
            ptx.inst.ex2.approx.ftz.f32(w, w)
            ptx.inst.mul.f32(w, w, dt_t)
            for i in range(4):
                lo, hi = bf16x2_to_f32(raw[i])
                ptx.inst.mul.f32(lo, lo, w)
                ptx.inst.mul.f32(hi, hi, w)
                ptx.inst.cvt.rn.bf16x2.f32(packed[i], hi, lo)
            ptx.inst.st.shared.v4.b32(ptx.addr(s_thr, r_off * S) if pss else ptx.addr(s_thr),
                                      [packed[i] for i in range(4)])

        mm = WarpMma(nfrag=8)
        a_addr = sx + ((warp << 5) + ldsm_lane_offset(lane, S, "a_km"))   # m origin = 16*warp elems
        b_addr = sB + ldsm_lane_offset(lane, S, "b_kn")
        ptx.cp.async_.wait_group(0)
        ptx.bar.sync(0)
        mm.gemm(a_addr, "a_km", S, b_addr, "b_kn", S, ksteps=Q // 16)

        # Epilogue: p = 64*pb + 16*warp + gid (+8), n = 64*nb + 8*nf + 2*tig.
        gid = lane >> 2
        tig = lane & 3
        p0 = (pb << 6) + (warp << 4) + gid
        out0 = gaddr(pst, ((bc * H + h) * P + p0) * N + (nb << 6) + (tig << 1), 4)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * N * 4 + nf * 32
                ptx.inst.st.global_.v2.f32(ptx.addr(out0, off) if off else ptx.addr(out0),
                                           [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.ret()

    return kernel(
        in_specs=(Tile(Bz, L, G, N, bf16), Tile(Bz, L, H, P, bf16),
                  Tile(Bz, H, NC, Q, f32), Tile(Bz, H, NC, Q, f32)),
        out_specs=(Tile(Bz, NC, H, P, N, f32),),
        grid=(H, (P // 64) * NB, Bz * NC),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
    )(chunk_state_fwd)

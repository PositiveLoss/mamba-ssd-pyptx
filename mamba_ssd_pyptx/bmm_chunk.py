"""Stage 2 — ``bmm_chunk_fwd``: intra-chunk ``CB = C @ B^T``.

    CB[b, c, g, i, j] = sum_n C[b, c*Q + i, g, n] * B[b, c*Q + j, g, n]      (f32)

A plain batched GEMM with M = N_out = Q and K = dstate. Both operands are
"K-contiguous" (dstate is the innermost dim of B and C), so C is the A
operand stored [m][k] and B is the B operand stored [n][k]: neither
``ldmatrix`` needs ``.trans``.

CTA = 4 warps = one 64 x 64 output tile; warp ``w`` owns rows
``16w .. 16w + 15``. Both 64 x dstate operand tiles are staged into SMEM
with ``cp.async`` in one shot (dstate <= 256 keeps that under 70 KB).
"""
from __future__ import annotations

import functools

from pyptx import Tile, kernel, ptx, smem
from pyptx.types import bf16, f32

from ._lib import WarpMma, cp_async_tile, gaddr, ldsm_lane_offset, smem_stride, sreg, udiv

THREADS = 128


@functools.lru_cache(maxsize=None)
def build_bmm_chunk(Bz: int, L: int, G: int, N: int, Q: int, *, causal: bool = False):
    assert Q % 64 == 0 and L % Q == 0 and N % 64 == 0
    NC = L // Q
    S = smem_stride(N)                      # bytes per padded SMEM row
    TILE = 64 * S
    SMEM = 2 * TILE

    def bmm_chunk_fwd(C, B, CB):
        pc, pb, pcb = ptx.global_ptrs(C, B, CB)
        ib = sreg(ptx.special.ctaid.x())
        jb = sreg(ptx.special.ctaid.y())
        zid = sreg(ptx.special.ctaid.z())        # (b * NC + c) * G + g
        if causal:
            ptx.ret(pred=jb > ib)                # upper blocks never read
        tid = sreg(ptx.special.tid.x())
        warp = tid >> 5
        lane = tid & 31
        bc = udiv(zid, G)
        g = zid - bc * G

        s0 = smem.base()
        row_c = (bc * Q + (ib << 6)) * G + g     # (b*L + c*Q + ib*64) * G + g
        row_b = (bc * Q + (jb << 6)) * G + g
        load_c = cp_async_tile(gaddr(pc, row_c * N, 2), s0, rows=64, row_bytes=N * 2,
                               g_row_bytes=G * N * 2, s_stride=S, tid=tid, nthreads=THREADS)
        load_b = cp_async_tile(gaddr(pb, row_b * N, 2), s0 + TILE, rows=64, row_bytes=N * 2,
                               g_row_bytes=G * N * 2, s_stride=S, tid=tid, nthreads=THREADS)
        load_c()
        load_b()
        ptx.cp.async_.commit_group()

        mm = WarpMma(nfrag=8)
        a_addr = s0 + ((warp << 4) * S + ldsm_lane_offset(lane, S, "a_mk"))
        b_addr = s0 + (TILE + ldsm_lane_offset(lane, S, "b_nk"))
        ptx.cp.async_.wait_group(0)
        ptx.bar.sync(0)
        mm.gemm(a_addr, "a_mk", S, b_addr, "b_nk", S, ksteps=N // 16)

        # Epilogue: row i = 64*ib + 16*warp + gid (+8), col j = 64*jb + 8*nf + 2*tig.
        gid = lane >> 2
        tig = lane & 3
        i0 = (ib << 6) + (warp << 4) + gid
        out0 = gaddr(pcb, (zid * Q + i0) * Q + (jb << 6) + (tig << 1), 4)
        for nf in range(8):
            for half in range(2):
                off = half * 8 * Q * 4 + nf * 32
                ptx.inst.st.global_.v2.f32(ptx.addr(out0, off) if off else ptx.addr(out0),
                                           [mm.acc[4 * nf + 2 * half], mm.acc[4 * nf + 2 * half + 1]])
        ptx.ret()

    return kernel(
        in_specs=(Tile(Bz, L, G, N, bf16), Tile(Bz, L, G, N, bf16)),
        out_specs=(Tile(Bz, NC, G, Q, Q, f32),),
        grid=(Q // 64, Q // 64, Bz * NC * G),
        block=(THREADS, 1, 1),
        arch="auto",
        smem=SMEM,
        extern_smem=True,
    )(bmm_chunk_fwd)


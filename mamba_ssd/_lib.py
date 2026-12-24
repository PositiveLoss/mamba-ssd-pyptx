"""Small emit helpers shared by the SSD kernels.

Everything here runs at *trace time*: each helper emits a handful of PTX
instructions through pyptx and returns registers. Nothing is executed in
Python on the GPU's behalf.

Conventions used throughout the kernels
---------------------------------------
* Global tensors are contiguous row-major. Index math is done on u32
  *element* offsets; the byte offset is widened to 64 bits with
  ``mul.wide.u32`` right before it is added to a pointer (`gaddr`).
  Wrappers assert that every tensor has fewer than 2**32 elements.
* Shared-memory tiles are bf16, row-major, with every row padded by 16
  bytes. A padded row stride of (cols * 2 + 16) bytes makes the eight
  row addresses of each ``ldmatrix`` 8x8 load fall in distinct bank
  groups, so ``ldmatrix`` is conflict-free without an XOR swizzle.
* Tensor-core work is ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``.
  One warp owns a 16 x (8 * nfrag) accumulator tile.
"""
from __future__ import annotations

import struct
import warnings

from pyptx import ptx, reg
from pyptx.types import b32, b64, bf16, f32, u32, u64

# pyptx 0.1.1's validator has no spec entry for mma.sync (it still emits it
# verbatim and ptxas checks it); keep that one advisory warning quiet.
warnings.filterwarnings("ignore", message=r"No spec registered for 'mma\.sync")

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def fimm(x: float) -> str:
    """PTX hex literal for an f32 immediate (``0fXXXXXXXX``)."""
    return "0f" + struct.pack(">f", float(x)).hex().upper()


def sreg(special) -> reg.Reg:
    """Copy a special register (``%tid.x``, ``%ctaid.y``...) into a u32 reg."""
    return reg.from_(special, u32)


def gaddr(base, elem_off, elem_bytes: int):
    """``base + elem_off * elem_bytes`` as a 64-bit global address register."""
    wide = reg.scalar(u64)
    ptx.inst.mul.wide.u32(wide, elem_off, elem_bytes)
    out = reg.scalar(b64)
    ptx.inst.add.s64(out, base, wide)
    return out


def udiv(a, d: int):
    if d == 1:
        return a
    out = reg.scalar(u32)
    ptx.inst.div.u32(out, a, d)
    return out


def urem(a, d: int):
    out = reg.scalar(u32)
    ptx.inst.rem.u32(out, a, d)
    return out


def f32_reg(init: float | None = None):
    r = reg.scalar(f32)
    if init is not None:
        ptx.inst.mov.f32(r, fimm(init))
    return r


def exp_(dst, src) -> None:
    """``dst = exp(src)`` via ``ex2.approx.ftz`` (scale by log2(e) first)."""
    ptx.inst.mul.f32(dst, src, fimm(LOG2E))
    ptx.inst.ex2.approx.ftz.f32(dst, dst)


def bf16x2_to_f32(packed):
    """Unpack a b32 holding two bf16 values into (lo, hi) f32 registers.

    bf16 is the top half of an f32, so this is a shift and a mask.
    """
    lo = reg.scalar(b32)
    hi = reg.scalar(b32)
    ptx.inst.shl.b32(lo, packed, 16)
    ptx.inst.and_.b32(hi, packed, 0xFFFF0000)
    flo = reg.scalar(f32)
    fhi = reg.scalar(f32)
    ptx.inst.mov.b32(flo, lo)
    ptx.inst.mov.b32(fhi, hi)
    return flo, fhi


def pack_bf16x2(lo, hi):
    """Round two f32 values to bf16 (RNE) and pack them: ``lo`` in bits 0..15."""
    out = reg.scalar(b32)
    ptx.inst.cvt.rn.bf16x2.f32(out, hi, lo)
    return out


def zero_fill(arr) -> None:
    for i in range(len(arr)):
        ptx.inst.mov.f32(arr[i], fimm(0.0))


def silu_(dst, z) -> None:
    """``dst = z * sigmoid(z)`` (in f32)."""
    t = reg.scalar(f32)
    ptx.inst.mul.f32(t, z, fimm(-LOG2E))
    ptx.inst.ex2.approx.ftz.f32(t, t)
    ptx.inst.add.f32(t, t, fimm(1.0))
    ptx.inst.rcp.approx.ftz.f32(t, t)
    ptx.inst.mul.f32(dst, z, t)


# ---------------------------------------------------------------------------
# Shared-memory tiles + warp-level mma.sync
# ---------------------------------------------------------------------------

def smem_stride(cols: int) -> int:
    """Padded row stride, in bytes, of a bf16 SMEM tile with ``cols`` columns."""
    return cols * 2 + 16


def ldsm_lane_offset(lane, stride: int, kind: str):
    """Per-lane byte offset of the row pointer each lane hands to ``ldmatrix.x4``.

    ``kind`` names the operand and how it is stored in SMEM:

    ``"a_mk"`` A operand stored [m][k] (k contiguous), no transpose
    ``"a_km"`` A operand stored [k][m] (m contiguous), ``.trans``
    ``"b_nk"`` B operand stored [n][k] (k contiguous), no transpose
    ``"b_kn"`` B operand stored [k][n] (n contiguous), ``.trans``

    For A, one x4 load fills the whole m16k16 fragment {a0, a1, a2, a3}.
    For B, one x4 load covers k16 x n16 = two n8 fragments:
    {r0, r1} is the fragment for columns n0..n0+7, {r2, r3} for n0+8..n0+15.
    """
    if kind in ("a_mk", "b_kn"):
        # row = lane % 16, column block = lane / 16 -> +8 elements
        row = lane & 15
        col_b = (lane >> 4) << 4
    elif kind in ("a_km", "b_nk"):
        # row = (lane % 8) + 8 * (lane / 16), column block = (lane / 8) % 2
        row = (lane & 7) + ((lane >> 4) << 3)
        col_b = ((lane >> 3) & 1) << 4
    else:
        raise ValueError(kind)
    return row * stride + col_b


class WarpMma:
    """A warp's 16 x (8 * nfrag) f32 accumulator plus fragment registers."""

    def __init__(self, nfrag: int):
        assert nfrag % 2 == 0
        self.nfrag = nfrag
        self.acc = reg.array(f32, nfrag * 4)
        self.a = reg.array(b32, 4)
        self.b = reg.array(b32, nfrag * 2)
        zero_fill(self.acc)

    def gemm(self, a_addr, a_kind: str, a_stride: int,
             b_addr, b_kind: str, b_stride: int, ksteps: int) -> None:
        """``acc += A[16 x 16*ksteps] @ B[16*ksteps x 8*nfrag]`` from SMEM.

        ``a_addr`` / ``b_addr`` are u32 shared addresses of the operand
        origins with the lane offset from :func:`ldsm_lane_offset` already
        added. Per-step offsets are folded into the address immediates.
        """
        a_trans = a_kind == "a_km"
        b_trans = b_kind == "b_kn"
        for kk in range(ksteps):
            a_off = kk * 16 * (a_stride if a_trans else 2)
            ptx.ldmatrix(dst=[self.a[i] for i in range(4)],
                         src=ptx.addr(a_addr, a_off) if a_off else ptx.addr(a_addr),
                         layout="m8n8.x4", trans=a_trans)
            for np_ in range(self.nfrag // 2):
                if b_trans:
                    b_off = kk * 16 * b_stride + np_ * 32
                else:
                    b_off = np_ * 16 * b_stride + kk * 32
                ptx.ldmatrix(dst=[self.b[4 * np_ + i] for i in range(4)],
                             src=ptx.addr(b_addr, b_off) if b_off else ptx.addr(b_addr),
                             layout="m8n8.x4", trans=b_trans)
            for nf in range(self.nfrag):
                acc = [self.acc[nf * 4 + i] for i in range(4)]
                ptx.mma.sync(
                    shape=(16, 8, 16),
                    dtype_d=f32, dtype_a=bf16, dtype_b=bf16, dtype_c=f32,
                    d=acc, a=[self.a[i] for i in range(4)],
                    b=[self.b[2 * nf], self.b[2 * nf + 1]], c=acc,
                    a_layout="row", b_layout="col",
                )


    def gemm_areg(self, a_frags, b_addr, b_kind: str, b_stride: int, ksteps) -> None:
        """Like :meth:`gemm` but the A fragments are already in registers.

        ``a_frags[kk]`` is the 4-register m16k16 A fragment for k-step ``kk``;
        ``ksteps`` is an iterable of the k-steps to run.
        """
        b_trans = b_kind == "b_kn"
        for kk in ksteps:
            for np_ in range(self.nfrag // 2):
                if b_trans:
                    b_off = kk * 16 * b_stride + np_ * 32
                else:
                    b_off = np_ * 16 * b_stride + kk * 32
                ptx.ldmatrix(dst=[self.b[4 * np_ + i] for i in range(4)],
                             src=ptx.addr(b_addr, b_off) if b_off else ptx.addr(b_addr),
                             layout="m8n8.x4", trans=b_trans)
            for nf in range(self.nfrag):
                acc = [self.acc[nf * 4 + i] for i in range(4)]
                ptx.mma.sync(
                    shape=(16, 8, 16),
                    dtype_d=f32, dtype_a=bf16, dtype_b=bf16, dtype_c=f32,
                    d=acc, a=list(a_frags[kk]),
                    b=[self.b[2 * nf], self.b[2 * nf + 1]], c=acc,
                    a_layout="row", b_layout="col",
                )


class CpAsyncTile:
    """Emitter of ``cp.async.cg`` 16-byte copies for one rows x row_bytes tile.

    The per-thread addresses are computed once (in :func:`cp_async_tile`);
    calling the object emits the copies, with two extra offsets (e.g. a
    K-block or a pipeline stage) folded into address immediates. ``gptr`` is
    the per-thread 64-bit source pointer; kernels may advance it in place.
    """

    def __init__(self, g_thr, s_thr, passes: int, rows_per_pass: int, g_row_bytes: int, s_stride: int):
        self.gptr = g_thr
        self.sptr = s_thr
        self.passes = passes
        self.rows_per_pass = rows_per_pass
        self.g_row_bytes = g_row_bytes
        self.s_stride = s_stride

    def __call__(self, g_extra: int = 0, s_extra: int = 0, pred=None) -> None:
        for p in range(self.passes):
            go = g_extra + p * self.rows_per_pass * self.g_row_bytes
            so = s_extra + p * self.rows_per_pass * self.s_stride
            assert go < 2 ** 31
            ptx.cp.async_.cg(ptx.addr(self.sptr, so) if so else ptx.addr(self.sptr),
                             ptx.addr(self.gptr, go) if go else ptx.addr(self.gptr), 16, pred=pred)


def cp_async_tile(g_ptr, s_addr, *, rows: int, row_bytes: int, g_row_bytes: int,
                  s_stride: int, tid, nthreads: int) -> CpAsyncTile:
    """Set up ``cp.async`` copies of a rows x row_bytes tile (see :class:`CpAsyncTile`)."""
    cpr = row_bytes // 16                       # 16-byte chunks per row
    assert row_bytes % 16 == 0 and nthreads % cpr == 0
    rows_per_pass = nthreads // cpr
    assert rows % rows_per_pass == 0
    passes = rows // rows_per_pass
    shift = cpr.bit_length() - 1
    assert 1 << shift == cpr, "chunks per row must be a power of two"
    assert g_row_bytes % 16 == 0, "global row pitch must be a multiple of 16 bytes"
    row = tid >> shift
    chunk = tid & (cpr - 1)
    g_thr = gaddr(g_ptr, row * (g_row_bytes // 16) + chunk, 16)
    s_thr = s_addr + (row * s_stride + chunk * 16)
    return CpAsyncTile(g_thr, s_thr, passes, rows_per_pass, g_row_bytes, s_stride)


def xor_sum(val, masks) -> None:
    """In-place f32 butterfly sum over the lanes that differ in ``masks`` bits.

    ``xor_sum(v, (1, 2))`` sums the 4 lanes of an mma row group (same gid);
    ``xor_sum(v, (4, 8, 16))`` sums the 8 lanes that share a column (same tig).
    """
    for m in masks:
        src = reg.scalar(b32)
        ptx.inst.mov.b32(src, val)
        tmp = reg.scalar(b32)
        ptx.inst.shfl.sync.bfly.b32(tmp, src, m, 31, -1)
        tf = reg.scalar(f32)
        ptx.inst.mov.b32(tf, tmp)
        ptx.inst.add.f32(val, val, tf)


# dt value for the padded tail of a sequence: softplus and the clamp at dt_min = 0 both turn it into an exact
# 0 (as do their gradients), so the tail neither decays nor feeds the state, like masking it would.
DT_PAD = -1e30


def pack_activation(t, pad: int):
    """Contiguous bf16 with zero tail. Only clear the tail, not the entire buffer."""
    import torch

    if not pad:
        return t.to(torch.bfloat16).contiguous()
    length = t.shape[1]
    out = t.new_empty((t.shape[0], length + pad, *t.shape[2:]), dtype=torch.bfloat16)
    out[:, :length].copy_(t)
    out[:, length:].zero_()
    return out


def pad_dt(dt, pad: int, dt_min: float):
    """``dt`` as contiguous f32 padded with ``pad`` positions, and the ``L_valid`` to build the kernels with.

    With ``dt_min == 0`` (the default limit) the tail is filled with :data:`DT_PAD` and ``L_valid`` is the
    padded length, so the kernels do not depend on the exact sequence length and one build serves every
    length of the same chunk count. Otherwise the tail is masked inside the kernels (``L_valid`` = length).
    """
    import torch.nn.functional as F
    dt = dt.float()
    length = dt.shape[1]
    if not pad:
        return dt.contiguous(), length
    if float(dt_min) == 0.0:
        return F.pad(dt, (0, 0, 0, pad), value=DT_PAD).contiguous(), length + pad
    return F.pad(dt, (0, 0, 0, pad)).contiguous(), length


_libcuda = None


def ensure_cuda_context(device_index: int) -> None:
    """Make the device's primary context current on this thread if none is.

    pyptx launches through the driver API and relies on a current context;
    autograd runs backward on its own worker thread, where (unlike torch's
    runtime-API calls) nothing has made one current yet.
    """
    import ctypes
    global _libcuda
    if _libcuda is None:
        _libcuda = ctypes.CDLL("libcuda.so.1")
    cur = ctypes.c_void_p()
    if _libcuda.cuCtxGetCurrent(ctypes.byref(cur)) == 0 and cur.value:
        return
    dev = ctypes.c_int()
    ctx = ctypes.c_void_p()
    assert _libcuda.cuDeviceGet(ctypes.byref(dev), device_index) == 0
    assert _libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    assert _libcuda.cuCtxSetCurrent(ctx) == 0


def make_entry(name: str, all_params: tuple, present: list, body):
    """Build ``def name(<present params>): body(<all params, None if absent>)``.

    pyptx binds tensors to the entry's positional parameters by name, so each
    optional-input combination needs its own signature.
    """
    args = ", ".join(n if n in present else "None" for n in all_params)
    src = f"def {name}({', '.join(present)}):\n    body({args})\n"
    ns = {"body": body}
    exec(src, ns)
    return ns[name]

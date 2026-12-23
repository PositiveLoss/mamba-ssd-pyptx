# mamba-ssd-pyptx

Mamba-2 SSD (`mamba_chunk_scan_combined`), forward and backward, written as handwritten
[pyptx](https://pyptx.dev) kernels for Ampere-class GPUs (`cp.async` + `ldmatrix` + `mma.sync`,
`arch="auto"`; developed on an RTX 3090 / sm_86).

![Mamba-2 SSD: the five forward kernels and the chunked block decomposition of y = M x](docs/ssd.svg)

## Install

Straight from GitHub (needs an NVIDIA GPU, sm_80 or newer, and a CUDA build of PyTorch):

```bash
pip install "mamba-ssd-pyptx @ git+https://github.com/PositiveLoss/mamba-ssd-pyptx.git"
# or with uv
uv pip install "mamba-ssd-pyptx @ git+https://github.com/PositiveLoss/mamba-ssd-pyptx.git"
```

Pin a branch, tag or commit with `@<ref>` after `.git`, e.g. `...mamba-ssd-pyptx.git@main`.
In a `pyproject.toml` or `requirements.txt`, use the same `mamba-ssd-pyptx @ git+https://...` line.
The distribution is `mamba-ssd-pyptx`; the import is `mamba_ssd`.

## Kernels

| stage | file | what |
| --- | --- | --- |
| 1 | `chunk_cumsum.py` | dt + bias → softplus → clamp, warp-shuffle scan → `dA_cumsum` |
| 2 | `bmm_chunk.py` | `CB = C Bᵀ` per chunk (mma.sync) |
| 3 | `chunk_state.py` | chunk end states; `exp(dA_last − dA_t)·dt_t` fused into the B tile in registers |
| 4 | `state_passing.py` | sequential recurrence over chunks (v4 loads, unrolled ×4) |
| 5 | `chunk_scan.py` | `exp(dA)·C sᵀ` + `(L∘CB) x` into one accumulator, `+ D·x`, `· silu(z)` |

`fuse_cb=True` skips stage 2: `chunk_scan` recomputes `C Bᵀ` per warp and turns the f32
accumulator straight into the bf16 A fragment of the second GEMM, so CB never reaches HBM.

```python
from mamba_ssd import mamba_chunk_scan_combined
y = mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size=128, D=D, z=z, dt_bias=dt_bias,
                              dt_softplus=True)                # same signature as mamba_ssm
```

Constraints: bf16 `x/B/C/z`; `chunk_size ∈ {64,128,256}`; `headdim % 64 == 0`;
`dstate ∈ {64,128,256}`; any `seqlen` (padded internally); no `seq_idx`/`cu_seqlens`.

### Backward

`ssd_bwd.py` recomputes dt / `dA_cumsum`, CB and the chunk states with the forward kernels (the forward
saves only its inputs and, with `z`, the pre-gate output), then runs six backward kernels. The scalar
gradients (dt, A, dt_bias) are accumulated per position as d`dA_cumsum` and d`dt` in two fp32 buffers
(`red.global.add`) and resolved at the end.

| file | computes |
| --- | --- |
| `bwd_elementwise.py` · dy | `dy = dout·silu(z)`, `dz` (only with z) |
| `bwd_state_passing.py` | reverse recurrence `G_c = exp(dA_last) G_{c+1} + dyᵀ(exp(dA)·C)` → per-chunk state gradients, `d initial_states`, d`dA_last` (mirror of the fused forward kernel) |
| `bwd_dcb.py` | diagonal blocks: `dM = dy xᵀ` per head → dCB (summed over the group's heads), intra-chunk d`dA` / d`dt`, dD |
| `bwd_dx.py` | `dx = w·B Gᵀ + Mᵀ dy + D·dy` (transpose of `chunk_scan`, M built in SMEM and read with `ldmatrix.trans`) |
| `bwd_dbc.py` | dC and dB: per-head state terms + their d`dA` / d`dt`, then `dCB·B` / `dCBᵀ·C` |
| `bwd_elementwise.py` · dt | reverse cumsum of d`dA` within each chunk, `dA`, the softplus / clamp / bias chain |

`reference_bwd.py` is the same decomposition in fp32 PyTorch (exact against autograd); every kernel is
tested against its piece, and the assembled gradients against autograd through `ssd_ref`.
`mamba_chunk_scan_combined(..., backward="reference")` still differentiates the PyTorch reference.

Backward (ms, RTX 3090, with D, z and dt_bias; `benchmarks/bench_bwd.py`):

| config | pyptx bwd | Triton bwd | pyptx fwd+bwd | Triton fwd+bwd |
| --- | --- | --- | --- | --- |
| B4 L2048 H32 P64 N128 Q64 | **1.24** | 2.64 | **1.94** | 3.84 |
| B4 L2048 H32 P64 N128 Q128 | **1.14** | 2.06 | **1.81** | 3.04 |
| B2 L4096 H32 P64 N128 Q256 | **1.29** | 2.06 | **2.01** | 2.94 |
| B8 L1024 H24 P64 N64 Q64 | **0.78** | 2.08 | **1.23** | 2.70 |

`dx_bwd` runs single-buffered with `.minnctapersm 4`: like `chunk_scan`, it is latency-bound, and the
occupancy gain beats double-buffering (209 → 165 µs at Q128, about 80% of its DRAM floor).

Gradient error against the fp32 reference is the same as Triton's (≈3e-3 relative, from bf16
operands), except dD (≈1e-3; Triton keeps it in fp32).

## Performance (RTX 3090, forward with D and z, ms)

| config | pyptx | pyptx + fuse_cb | Triton (mamba_ssm) |
| --- | --- | --- | --- |
| B4 L2048 H32 P64 N128 Q64 | **0.390** | 0.413 | 0.939 |
| B4 L2048 H32 P64 N128 Q128 | **0.347** | 0.451 | 0.718 |
| B2 L4096 H32 P64 N128 Q256 | **0.426** | 0.564 | 0.664 |
| B8 L1024 H24 P64 N64 Q64 | 0.232 | **0.219** | 0.469 |

Stages 3 and 4 run as one kernel by default (`chunk_state_passing.py`, `fuse_state=False` to split
them). On its own, `state_passing` was already at DRAM bandwidth (~830 GB/s, the same as
`torch.clone`): most of its time was reading the f32 per-chunk states that `chunk_state` had just
written. The fused kernel walks the chunks of one (batch, head, 64×64 state tile) in order and keeps
the running state in the f32 `mma` accumulators. `x`, `B`, `dt` and `dA` for the next chunk are
prefetched (x via double-buffered `cp.async`) while the current chunk's GEMM runs, so only the bf16
states and the final state reach HBM. Compared with the two kernels (`benchmarks/bench_state_passing.py`)
it is 1.5–3.2× faster; compared with Triton's chunk_state + state_passing, 1.2–3.8× faster.

`chunk_scan` (B4 L2048 H32 Q128, with D and z) went 254 → 193 µs in a second pass. It is now within about 10% of the
DRAM floor for its ~140 MB of unique traffic. The second pass made three changes:

- It runs single-buffered with `.maxntid`/`.minnctapersm 5`, which brings it to 96 registers and 18 KB SMEM.
  This kernel is bound by occupancy and memory latency, so more resident CTAs beat double-buffering.
  (`.minnctapersm` is ignored by ptxas without `.maxntid`.)
- `D * x` uses the x rows already staged in SMEM for the last causal block instead of re-reading x.
- `out_x` (the pre-gate output) is only written when intermediates are requested.

What mattered for `chunk_scan` (599 → 254 µs at B4 L2048 Q128; Triton 395 µs), found with
`benchmarks/ablate_chunk_scan.py`:

1. **Grid order:** heads are the fastest grid dimension, so CTAs that read the same CB block and C tile
   run back to back and hit in L2. With heads slowest, the 6 MB L2 had evicted them before the next
   head ran. The same change in `chunk_state` took it from 176 to 132 µs.
2. **Epilogue loads issued first:** x/z/D are loaded at kernel start. In the epilogue they sat behind
   `out` stores that ptxas must assume may alias them, so every load was serialized.
3. **Coalesced epilogue:** accumulators go through an f32 SMEM tile, and each thread then handles 8
   consecutive outputs with 16-byte loads and stores, instead of the 4-byte accesses of the fragment layout.

## Tests and benchmark

```bash
uv venv && uv pip install -e '.[dev]'   # extras: test, bench, lint (dev = all three)
pytest -q                         # stages vs references, end-to-end vs sequential scan / Triton, autograd, CUDA graphs
python benchmarks/bench_ssd.py    # forward
python benchmarks/bench_bwd.py    # backward
```

Lint and type-check (config in `pyproject.toml`; both run clean):

```bash
ruff check .        # pycodestyle, pyflakes, isort, bugbear, pyupgrade, simplify, ...
pyright             # standard mode over mamba_ssd/, tests/, benchmarks/
```

## License

MIT © 2026 Yehor Smoliakov, see [LICENSE](LICENSE). `third_party/mamba` is a vendored copy of
[state-spaces/mamba](https://github.com/state-spaces/mamba) under its own Apache-2.0 license.

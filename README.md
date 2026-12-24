# mamba-ssd-pyptx

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![GPU: sm_80+](https://img.shields.io/badge/GPU-NVIDIA%20sm__80%2B-76b900.svg)
![pyptx 0.1.1](https://img.shields.io/badge/pyptx-0.1.1-orange.svg)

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
> [!NOTE]
> The distribution is `mamba-ssd-pyptx`; the import is `mamba_ssd`.

```python
from mamba_ssd import mamba_chunk_scan_combined

y = mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size=128, D=D, z=z, dt_bias=dt_bias,
                              dt_softplus=True)                # same signature as mamba_ssm
```

> [!IMPORTANT]
> **Supported inputs:** bf16 `x`, `B`, `C`, `z`; `chunk_size` ∈ {64, 128, 256}; `headdim % 64 == 0`;
> `dstate` ∈ {64, 128, 256}; any `seqlen` (padded internally). `seq_idx` / `cu_seqlens` are not supported.

> [!NOTE]
> **Compilation.** Each kernel is specialized on its shapes and traced into PTX on first use (about 250 ms for
> the forward and backward of a new shape). Specializations depend on the batch size and the length *rounded up
> to the chunk size*, not on the exact length (the padded tail of `dt` is filled with a value that softplus and
> the `dt_min = 0` clamp turn into an exact 0; with `dt_min > 0` the tail is masked in the kernels instead, per
> exact length). The traced PTX is kept on disk in `~/.cache/mamba_ssd` (`MAMBA_SSD_CACHE_DIR` moves it,
> `MAMBA_SSD_DISK_CACHE=0` turns it off), so a later process with the same shapes starts without tracing.

## The SSD in one page

Per head, with $`x_t \in \mathbb{R}^{P}`$, $`B_t, C_t \in \mathbb{R}^{N}`$ and a scalar decay $`A < 0`$,
the Mamba-2 SSD is the linear recurrence

```math
\Delta_t = \mathrm{softplus}(dt_t + b), \qquad
h_t = e^{\Delta_t A}\, h_{t-1} + \Delta_t\, x_t B_t^{\top} \in \mathbb{R}^{P \times N}, \qquad
y_t = \bigl(h_t C_t + D\, x_t\bigr) \odot \mathrm{silu}(z_t).
```

Unrolled, it is one matrix product $`y = M x`$ with a lower-triangular (semiseparable) $`M`$:

```math
M_{ts} = C_t^{\top} B_s \; e^{a_t - a_s} \; \Delta_s \quad (s \le t), \qquad a_t = \sum_{r \le t} \Delta_r A .
```

Split the sequence into chunks of $`Q`$ tokens. Blocks on the diagonal of $`M`$ are small and dense;
blocks below it have rank $`N`$, so they are never built and go through a per-chunk state instead.
With $`a`$ now the cumulative sum *within* a chunk and $`a_Q`$ its last value, a token $`t`$ in chunk $`c`$ gets

```math
y_t = \underbrace{\sum_{s \in c,\; s \le t} \bigl(C_t^{\top} B_s\bigr)\, e^{a_t - a_s}\, \Delta_s\, x_s}_{\text{intra-chunk: }(L \,\circ\, C B^{\top})\,(\Delta x)}
\;+\; \underbrace{e^{a_t}\, h_{c-1} C_t}_{\text{inter-chunk}} \;+\; D\, x_t ,
```

```math
s_c = \sum_{t \in c} e^{a_Q - a_t}\, \Delta_t\, x_t B_t^{\top}, \qquad
h_c = e^{a_Q}\, h_{c-1} + s_c .
```

The intra-chunk term costs $`O(Q)`$ per token and the inter-chunk term $`O(N)`$, so the whole scan is linear
in sequence length and almost all of it runs as `mma.sync` GEMMs.

## Forward kernels

| stage | file | computes |
| :---: | --- | --- |
| 1 | `chunk_cumsum.py` | $`\Delta = \mathrm{softplus}(dt + b)`$ (clamped), $`a = \mathrm{cumsum}(\Delta A)`$ by warp-shuffle scan |
| 2 | `bmm_chunk.py` | $`CB = C B^{\top}`$ per chunk |
| 3 | `chunk_state.py` | chunk states $`s_c`$; the weight $`e^{a_Q - a_t}\Delta_t`$ is fused into the B tile in registers |
| 4 | `state_passing.py` | $`h_c = e^{a_Q} h_{c-1} + s_c`$, sequential over chunks |
| 5 | `chunk_scan.py` | $`e^{a_t} h_{c-1} C_t + (L \circ CB)(\Delta x)`$ in one accumulator, $`+\,D x`$, $`\odot\,\mathrm{silu}(z)`$ |

> [!TIP]
> Stages 3 and 4 run as one kernel by default (`chunk_state_passing.py`; `fuse_state=False` splits them).
> `fuse_cb=True` skips stage 2: `chunk_scan` recomputes $`C B^{\top}`$ per warp and turns the f32 accumulator
> straight into the bf16 A fragment of the second GEMM, so CB never reaches HBM.

## Backward kernels

With `save_intermediates=True`, PyPTX autograd retains processed dt, cumulative decay, incoming
states and the unfused CB matrix until backward. This skips three launches (two with `fuse_cb=True`).
For batch b, padded length L, chunk size Q and dimensions H, P, G, N, additional live storage is
`8*b*L*H + 2*b*(L/Q)*H*P*N + 4*b*L*G*Q` bytes. Omit the last term with fused CB.
If x, z, B or C require padding or a contiguous copy, the cache also keeps those
packed bf16 activations. For all four together that adds up to 4*b*L*(H*P + G*N) bytes.
With multiple layers these activations can accumulate before backward.

When only x (or x and z) requires gradients, the Python autograd path skips the
incoming states in backward and omits the dCB, dB, dC and dt kernels. With frozen z,
it also skips the pre-gate output and dz. This is decided by requires_grad on the
actual SSD inputs, even when torch.autograd.grad later requests a subset. Frozen
model weights alone do not guarantee this case.

For a scalar skip coefficient per head, dD is the trace of the existing dy @ x.T
on diagonal tiles. Per-channel D retains its separate row sum. The column term of
ddA now uses -dt[j] times the corresponding ddt reduction within each tile.
These identities change fp32 reduction order. Backward results can vary slightly.

For gated full gradients, backward="compensated" keeps a bf16 residual of the
fp32 gate gradient and includes its product with x in the diagonal-block kernel.
This targets rounding in dM and costs one extra temporary of size 2*b*L*H*P
bytes during backward, a second MMA per K tile and extra traffic. The other
kernels still consume the original rounded dy. This option is not a general
accuracy guarantee. It is inactive without a gate or on the x-only shortcut.

For full gradients, by default `ssd_bwd.py` recomputes $`\Delta`$, $`a`$, CB and the chunk states with the forward kernels (the forward saves
only its inputs and, with `z`, the pre-gate output), then runs six backward kernels. The scalar gradients
($`dt`$, $`A`$, $`b`$) are accumulated per position as $`\partial a`$ and $`\partial\Delta`$ in two fp32
buffers (`red.global.add`) and resolved at the end.

| file | computes |
| --- | --- |
| `bwd_elementwise.py` · dy | $`dy = d\text{out} \odot \mathrm{silu}(z)`$ and $`dz`$ (only with `z`) |
| `bwd_state_passing.py` | reverse recurrence $`G_c = e^{a_Q} G_{c+1} + dy^{\top}(e^{a} \odot C)`$ → per-chunk state gradients, $`d\,h_0`$, $`\partial a_Q`$ (mirror of the fused forward kernel) |
| `bwd_dcb.py` | diagonal blocks: $`dM = dy\, x^{\top}`$ per head → $`dCB`$ (summed over the group's heads), intra-chunk $`\partial a`$ / $`\partial \Delta`$, $`dD`$ |
| `bwd_dx.py` | $`dx = w \odot (B G^{\top}) + M^{\top} dy + D\, dy`$ (transpose of `chunk_scan`; $`M`$ built in SMEM, read with `ldmatrix.trans`) |
| `bwd_dbc.py` | $`dC`$, $`dB`$: per-head state terms with their $`\partial a`$ / $`\partial \Delta`$, then $`dCB\,B`$ / $`dCB^{\top} C`$ |
| `bwd_elementwise.py` · dt | reverse cumsum of $`\partial a`$ within each chunk, $`dA`$, the softplus / clamp / bias chain |

`reference_bwd.py` is the same decomposition in fp32 PyTorch (exact against autograd). Every kernel is tested
against its piece, and the assembled gradients against autograd through `ssd_ref`.
`mamba_chunk_scan_combined(..., backward="reference")` still differentiates the PyTorch reference.

> [!NOTE]
> Gradient error against the fp32 reference matches Triton's (≈ 3·10⁻³ relative, from bf16 operands),
> except $`dD`$ (≈ 10⁻³; Triton keeps it in fp32).

## Performance

With `D`, `z` and `dt_bias`, times in ms (`benchmarks/bench_ssd.py`, `benchmarks/bench_bwd.py`).
B = batch, L = seqlen, H = heads, P = headdim, N = dstate, Q = chunk size.

- **RTX 3090** (sm_86, 936 GB/s).
- **RTX 5070 Laptop** (sm_120, 8 GB GDDR7, 384 GB/s, 50 W): torch 2.16 / CUDA 13.2, Triton 3.9. The card
  holds its 50 W power cap under load, so the SM clock varies from about 0.9 to 1.65 GHz. Each time is the median
  of three runs, each the median of 25 trials × 10 iterations. Times are about 2.5× the 3090's, roughly
  the bandwidth ratio.

**Forward**

| GPU | config | pyptx | pyptx + `fuse_cb` | Triton (mamba_ssm) | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 3090 | B4 L2048 H32 P64 N128 Q64 | **0.390** | 0.413 | 0.939 | 2.4× |
| 3090 | B4 L2048 H32 P64 N128 Q128 | **0.347** | 0.451 | 0.718 | 2.1× |
| 3090 | B2 L4096 H32 P64 N128 Q256 | **0.426** | 0.564 | 0.664 | 1.6× |
| 3090 | B8 L1024 H24 P64 N64 Q64 | 0.232 | **0.219** | 0.469 | 2.1× |
| 5070 Laptop | B4 L2048 H32 P64 N128 Q64 | 1.109 | **1.064** | 2.604 | 2.4× |
| 5070 Laptop | B4 L2048 H32 P64 N128 Q128 | **1.234** | 1.349 | 1.778 | 1.4× |
| 5070 Laptop | B2 L4096 H32 P64 N128 Q256 | **1.333** | 1.579 | 1.677 | 1.3× |
| 5070 Laptop | B8 L1024 H24 P64 N64 Q64 | 0.709 | **0.702** | 1.157 | 1.6× |

**Backward and training step**

| GPU | config | pyptx bwd | Triton bwd | pyptx fwd+bwd | Triton fwd+bwd | speedup (fwd+bwd) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3090 | B4 L2048 H32 P64 N128 Q64 | **1.24** | 2.64 | **1.94** | 3.84 | 2.0× |
| 3090 | B4 L2048 H32 P64 N128 Q128 | **1.14** | 2.06 | **1.81** | 3.04 | 1.7× |
| 3090 | B2 L4096 H32 P64 N128 Q256 | **1.29** | 2.06 | **2.01** | 2.94 | 1.5× |
| 3090 | B8 L1024 H24 P64 N64 Q64 | **0.78** | 2.08 | **1.23** | 2.70 | 2.2× |
| 5070 Laptop | B4 L2048 H32 P64 N128 Q64 | **3.74** | 6.98 | **5.78** | 9.93 | 1.7× |
| 5070 Laptop | B4 L2048 H32 P64 N128 Q128 | **3.49** | 5.46 | **5.57** | 7.96 | 1.4× |
| 5070 Laptop | B2 L4096 H32 P64 N128 Q256 | **3.44** | 5.17 | **5.79** | 7.48 | 1.3× |
| 5070 Laptop | B8 L1024 H24 P64 N64 Q64 | **2.34** | 3.68 | **3.39** | 5.21 | 1.5× |

<details>
<summary><b>What made it fast</b> (optimization notes)</summary>

#### Fused chunk_state + state_passing

On its own, `state_passing` was already at DRAM bandwidth (~830 GB/s, the same as `torch.clone`): most of
its time was reading the f32 per-chunk states that `chunk_state` had just written. The fused kernel walks
the chunks of one (batch, head, 64×64 state tile) in order and keeps the running state in the f32 `mma`
accumulators. `x`, `B`, `dt` and `dA` for the next chunk are prefetched (x via double-buffered `cp.async`)
while the current chunk's GEMM runs, so only the bf16 states and the final state reach HBM. Compared with
the two kernels (`benchmarks/bench_state_passing.py`) it is 1.5–3.2× faster; compared with Triton's
chunk_state + state_passing, 1.2–3.8× faster.

#### chunk_scan: 599 → 254 → 193 µs (B4 L2048 H32 Q128; Triton 395 µs)

First pass, found with `benchmarks/ablate_chunk_scan.py`:

1. **Grid order:** heads are the fastest grid dimension, so CTAs that read the same CB block and C tile
   run back to back and hit in L2. With heads slowest, the 6 MB L2 had evicted them before the next
   head ran. The same change in `chunk_state` took it from 176 to 132 µs.
2. **Epilogue loads issued first:** x/z/D are loaded at kernel start. In the epilogue they sat behind
   `out` stores that ptxas must assume may alias them, so every load was serialized.
3. **Coalesced epilogue:** accumulators go through an f32 SMEM tile, and each thread then handles 8
   consecutive outputs with 16-byte loads and stores, instead of the 4-byte accesses of the fragment layout.

Second pass, now within about 10% of the DRAM floor for its ~140 MB of unique traffic:

- Single-buffered with `.maxntid`/`.minnctapersm 5` (96 registers, 18 KB SMEM). The kernel is bound by
  occupancy and memory latency, so more resident CTAs beat double-buffering.
- $`D x`$ uses the x rows already staged in SMEM for the last causal block instead of re-reading x.
- `out_x` (the pre-gate output) is only written when intermediates are requested.

Note that ptxas ignores `.minnctapersm` unless `.maxntid` is also set.

#### Backward

- `dx_bwd` runs single-buffered with `.minnctapersm 4`: like `chunk_scan` it is latency-bound, and the
  occupancy gain beats double-buffering (209 → 165 µs at Q128, about 80% of its DRAM floor).
- `state_passing_bwd` uses one dy buffer and 2 CTAs/SM for $`Q \ge 128`$ (180 → 161 µs at Q128); at
  $`Q = 64`$ it is at its DRAM floor and keeps double-buffering.

</details>

## Development

```bash
git clone https://github.com/PositiveLoss/mamba-ssd-pyptx.git && cd mamba-ssd-pyptx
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

## Citation

If you use these kernels, please cite this repository:

```bibtex
@software{smoliakov2026mambassdpyptx,
  author = {Smoliakov, Yehor},
  title  = {mamba-ssd-pyptx: Mamba-2 {SSD} forward and backward as handwritten pyptx kernels},
  year   = {2026},
  url    = {https://github.com/PositiveLoss/mamba-ssd-pyptx},
  note   = {Version 0.1.0}
}
```

and the Mamba-2 paper that introduced the SSD algorithm:

```bibtex
@inproceedings{dao2024transformers,
  author    = {Dao, Tri and Gu, Albert},
  title     = {Transformers are {SSM}s: Generalized Models and Efficient Algorithms Through Structured State Space Duality},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024}
}
```

## License

MIT © 2026 Yehor Smoliakov, see [LICENSE](LICENSE). `third_party/mamba` is a vendored copy of
[state-spaces/mamba](https://github.com/state-spaces/mamba) under its own Apache-2.0 license.

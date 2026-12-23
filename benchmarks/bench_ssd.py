"""Forward-pass latency: pyptx SSD (unfused / fused CB) vs mamba_ssm Triton.

    python benchmarks/bench_ssd.py
"""
from typing import Any

import torch

from mamba_ssd_pyptx import ssd_forward, triton_ref

CONFIGS = [  # Bz, L, H, P, G, N, Q
    (4, 2048, 32, 64, 1, 128, 64),
    (4, 2048, 32, 64, 1, 128, 128),
    (2, 4096, 32, 64, 1, 128, 256),
    (8, 1024, 24, 64, 1, 64, 64),
]


def bench(fn, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    m = triton_ref.load()
    print(f"{'config':38s} {'pyptx':>8s} {'fused':>8s} {'triton':>8s}  (ms)")
    for Bz, L, H, P, G, N, Q in CONFIGS:
        x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
        dt = torch.randn(Bz, L, H, device="cuda") - 1
        A = -torch.rand(H, device="cuda") - 0.5
        B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
        C = torch.randn_like(B)
        D = torch.randn(H, device="cuda")
        z = torch.randn_like(x)
        kw: dict[str, Any] = dict(D=D, z=z, dt_softplus=True)
        t_u = bench(lambda: ssd_forward(x, dt, A, B, C, Q, **kw))
        t_f = bench(lambda: ssd_forward(x, dt, A, B, C, Q, fuse_cb=True, **kw))
        t_t = bench(lambda: m._mamba_chunk_scan_combined_fwd(x, dt, A, B, C, Q, **kw)) if m else float("nan")
        name = f"B{Bz} L{L} H{H} P{P} G{G} N{N} Q{Q}"
        print(f"{name:38s} {t_u:8.3f} {t_f:8.3f} {t_t:8.3f}", flush=True)


if __name__ == "__main__":
    main()

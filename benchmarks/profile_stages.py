"""Per-kernel GPU time of the full forward pass: pyptx (unfused, fused) vs Triton."""
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from mamba_ssd_pyptx import ssd_forward, triton_ref

Bz, L, H, P, G, N, Q = 4, 2048, 32, 64, 1, 128, 128


def main():
    m = triton_ref.load()
    x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
    dt = torch.randn(Bz, L, H, device="cuda") - 1
    A = -torch.rand(H, device="cuda") - 0.5
    B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
    C = torch.randn_like(B)
    kw: dict[str, Any] = dict(D=torch.randn(H, device="cuda"), z=torch.randn_like(x), dt_softplus=True)
    fns = {"pyptx": lambda: ssd_forward(x, dt, A, B, C, Q, **kw),
           "pyptx fused": lambda: ssd_forward(x, dt, A, B, C, Q, fuse_cb=True, **kw)}
    if m is not None:
        fns["triton"] = lambda: m._mamba_chunk_scan_combined_fwd(x, dt, A, B, C, Q, **kw)
    for name, f in fns.items():
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(10):
                f()
            torch.cuda.synchronize()
        print(f"== {name}")
        evs = [e for e in p.key_averages() if e.device_time_total > 0 and not e.key.startswith(("cu", "Activity"))]
        for e in sorted(evs, key=lambda e: -e.device_time_total):
            print(f"  {e.key[:48]:48s} {e.device_time_total / 10:8.1f} us")


if __name__ == "__main__":
    main()

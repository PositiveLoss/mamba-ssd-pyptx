"""Backward-pass latency (and forward + backward): pyptx vs mamba_ssm Triton.

    python benchmarks/bench_bwd.py
"""
from typing import Any

import torch
from bench_ssd import CONFIGS, bench

from mamba_ssd_pyptx import mamba_chunk_scan_combined, ssd_backward, ssd_forward, triton_ref


def main():
    m = triton_ref.load()
    print(f"{'config':38s} {'bwd':>8s} {'tri bwd':>8s} {'fwd+bwd':>8s} {'tri f+b':>8s}  (ms)")
    for Bz, L, H, P, G, N, Q in CONFIGS:
        x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
        dt = torch.randn(Bz, L, H, device="cuda") - 1
        A = -torch.rand(H, device="cuda") - 0.5
        B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
        C = torch.randn_like(B)
        D = torch.randn(H, device="cuda")
        z = torch.randn_like(x)
        bias = torch.randn(H, device="cuda") * 0.5
        dout = torch.randn_like(x)
        kw: dict[str, Any] = dict(D=D, z=z, dt_bias=bias, dt_softplus=True)
        _, _, im = ssd_forward(x, dt, A, B, C, Q, return_intermediates=True, **kw)
        ox = im["out_x"]
        t_b = bench(lambda: ssd_backward(dout, None, x, dt, A, B, C, Q, out_x=ox, **kw))

        leaves = [t.clone().requires_grad_() for t in (x, dt, A, B, C, D, z, bias)]

        def fb(fn):
            xx, dd, AA, BB, CC, DD, zz, bb = leaves
            out = fn(xx, dd, AA, BB, CC, Q, D=DD, z=zz, dt_bias=bb, dt_softplus=True)
            out.backward(dout)

        t_fb = bench(lambda: fb(mamba_chunk_scan_combined))
        t_tb = t_tfb = float("nan")
        if m is not None:
            t_tfb = bench(lambda: fb(m.mamba_chunk_scan_combined))
            xx, dd, AA, BB, CC, DD, zz, bb = leaves
            out = m.mamba_chunk_scan_combined(xx, dd, AA, BB, CC, Q, D=DD, z=zz, dt_bias=bb, dt_softplus=True)
            t_tb = bench(lambda: torch.autograd.grad(out, leaves, dout, retain_graph=True))
        name = f"B{Bz} L{L} H{H} P{P} G{G} N{N} Q{Q}"
        print(f"{name:38s} {t_b:8.3f} {t_tb:8.3f} {t_fb:8.3f} {t_tfb:8.3f}", flush=True)


if __name__ == "__main__":
    main()

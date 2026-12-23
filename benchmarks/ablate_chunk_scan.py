"""Where does chunk_scan spend its time? Times the kernel with sections removed.

    python benchmarks/ablate_chunk_scan.py

p1 = inter-chunk GEMM (C @ states^T), p2 = intra-chunk causal GEMM,
epilogue variants: D and/or z on or off. Outputs of ablated runs are wrong
on purpose; only the timings matter.
"""
import torch
from bench_chunk_scan import Bz, G, H, L, N, P, Q, bench

from mamba_ssd_pyptx import build_chunk_scan, ssd_forward


def main():
    torch.manual_seed(0)
    x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
    dt = torch.randn(Bz, L, H, device="cuda") - 1
    A = -torch.rand(H, device="cuda") - 0.5
    B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
    C = torch.randn_like(B)
    z = torch.randn_like(x)
    Dm = torch.randn(H, P, device="cuda")
    _, _, im = ssd_forward(x, dt, A, B, C, Q, dt_softplus=True, return_intermediates=True)
    base = (im["CB"], x, im["dt"], im["dA_cumsum"], C, im["states"])
    print(f"{'sections':14s} {'D+z':>8s} {'no D/z':>8s}   (us)")
    for ab in [(), ("p1",), ("p2",), ("p1", "p2"), ("p1", "p2mma"), ("p1", "p2cb"), ("p1", "p2cb", "p2ld")]:
        row = []
        for kw, extra in [(dict(has_D=True, has_z=True), (Dm, z)), (dict(has_D=False, has_z=False), ())]:
            k = build_chunk_scan(Bz, L, H, P, G, N, Q, _ablate=ab, **kw)
            row.append(bench(lambda: k(*base, *extra)))
        name = "all" if not ab else "no " + "+".join(ab)
        print(f"{name:14s} {row[0]:8.1f} {row[1]:8.1f}")
    print(f"{'torch clone(x)':14s} {bench(lambda: x.clone()):8.1f}")


if __name__ == "__main__":
    main()

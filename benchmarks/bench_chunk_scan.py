"""Time chunk_scan variants alone (and Triton's _chunk_scan_fwd) on one shape.

    python benchmarks/bench_chunk_scan.py [variant ...]   variants: name=kw1:val,kw2:val
"""
import sys

import torch

from mamba_ssd_pyptx import build_chunk_scan, ssd_forward, triton_ref

Bz, L, H, P, G, N, Q = 4, 2048, 32, 64, 1, 128, 128


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000


def main():
    torch.manual_seed(0)
    x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
    dt = torch.randn(Bz, L, H, device="cuda") - 1
    A = -torch.rand(H, device="cuda") - 0.5
    B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
    C = torch.randn_like(B)
    D = torch.randn(H, device="cuda")
    z = torch.randn_like(x)
    _, _, im = ssd_forward(x, dt, A, B, C, Q, D=D, z=z, dt_softplus=True, return_intermediates=True)
    Dm = D[:, None].expand(H, P).contiguous()
    args = (im["dt"], im["dA_cumsum"], C, im["states"], Dm, z)
    ref = None
    variants = [("base", {})]
    for a in sys.argv[1:]:
        name, _, kv = a.partition("=")
        variants.append((name, {k: eval(v) for k, v in (p.split(":") for p in kv.split(",") if p)}))
    for name, kw in variants:
        k = build_chunk_scan(Bz, L, H, P, G, N, Q, has_D=True, has_z=True, **kw)
        first = B if kw.get("fuse_cb") else im["CB"]
        out = k(first, x, *args)
        out = out[0] if isinstance(out, tuple) else out
        if ref is None:
            ref = out
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        print(f"{name:12s} {bench(lambda: k(first, x, *args)):8.1f} us   rel-diff vs base {err:.1e}")
    m = triton_ref.load()
    if m is not None:
        import mamba_ssm.ops.triton.ssd_chunk_scan as cs  # pyright: ignore[reportMissingImports]
        t = bench(lambda: cs._chunk_scan_fwd(im["CB"], x, im["dt"], im["dA_cumsum"], C, im["states"], D=D, z=z))
        print(f"{'triton':12s} {t:8.1f} us")


if __name__ == "__main__":
    main()

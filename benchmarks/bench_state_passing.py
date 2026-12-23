"""Fused chunk_state+state_passing vs the two separate kernels (and Triton's pair).

    python benchmarks/bench_state_passing.py
"""
import torch
from bench_chunk_scan import bench

from mamba_ssd_pyptx import build_chunk_state, build_state_passing, ssd_forward, triton_ref
from mamba_ssd_pyptx.chunk_state_passing import build_chunk_state_passing

CONFIGS = [(4, 2048, 32, 64, 1, 128, 128), (4, 2048, 32, 64, 1, 128, 64),
           (2, 4096, 32, 64, 1, 128, 256), (8, 1024, 24, 64, 1, 64, 64),
           (1, 8192, 24, 64, 1, 128, 128), (1, 2048, 8, 64, 1, 128, 128)]


def main():
    m = triton_ref.load()
    if m is not None:
        import mamba_ssm.ops.triton.ssd_chunk_state as cst  # pyright: ignore[reportMissingImports]
        import mamba_ssm.ops.triton.ssd_state_passing as stp  # pyright: ignore[reportMissingImports]
    print(f"{'config':34s} {'CTAs':>5s} {'3+4':>8s} {'fused':>8s} {'triton':>8s}  (us)   err")
    for Bz, L, H, P, G, N, Q in CONFIGS:
        NC = L // Q
        x = torch.randn(Bz, L, H, P, device="cuda").bfloat16()
        dt = torch.randn(Bz, L, H, device="cuda") - 1
        A = -torch.rand(H, device="cuda") - 0.5
        B = torch.randn(Bz, L, G, N, device="cuda").bfloat16()
        C = torch.randn_like(B)
        _, _, im = ssd_forward(x, dt, A, B, C, Q, dt_softplus=True, return_intermediates=True)
        d, cs = im["dt"], im["dA_cumsum"]
        k3 = build_chunk_state(Bz, L, H, P, G, N, Q)
        k4 = build_state_passing(Bz, NC, H, P * N, Q, has_init=False)
        kf = build_chunk_state_passing(Bz, L, H, P, G, N, Q, has_init=False)

        def sep(k3=k3, k4=k4, B=B, x=x, d=d, cs=cs, NC=NC):
            return k4(k3(B, x, d, cs).view(Bz, NC, H, P * N), cs)

        prev_ref, fin_ref = sep()
        prev, fin = kf(B, x, d, cs)
        err = max(((prev.float().view(-1) - prev_ref.float().view(-1)).norm() / prev_ref.float().norm()).item(),
                  ((fin.view(-1) - fin_ref.view(-1)).norm() / fin_ref.norm()).item())
        t_sep, t_f = bench(sep), bench(lambda: kf(B, x, d, cs))
        t_tri = float("nan")
        if m is not None:
            def tri():
                st = cst._chunk_state_fwd(B, x, d, cs, states_in_fp32=True)
                stp._state_passing_fwd(st.view(Bz, NC, H, P * N), cs[:, :, :, -1], out_dtype=torch.bfloat16)
            t_tri = bench(tri)
        name = f"B{Bz} L{L} H{H} P{P} N{N} Q{Q}"
        ctas = Bz * H * (P // 64) * (N // 64)
        print(f"{name:34s} {ctas:5d} {t_sep:8.1f} {t_f:8.1f} {t_tri:8.1f}   {err:.1e}", flush=True)


if __name__ == "__main__":
    main()

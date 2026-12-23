from typing import Any

import pytest
import torch

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("CUDA required", allow_module_level=True)


def rel_err(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def make_inputs(Bz=2, L=256, H=4, P=64, G=1, N=64, *, seed=0, D=None, z=False, bias=False,
                init=False, dt_scale=1.0) -> tuple[dict[str, Any], dict[str, Any]]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    def rn(*s, dtype=torch.float32):
        return torch.randn(*s, device="cuda", generator=g).to(dtype)
    t = dict(
        x=rn(Bz, L, H, P, dtype=torch.bfloat16),
        dt=rn(Bz, L, H) * dt_scale - 1.0,
        A=-(torch.rand(H, device="cuda", generator=g) * 2 + 0.25),
        B=rn(Bz, L, G, N, dtype=torch.bfloat16) * 0.5,
        C=rn(Bz, L, G, N, dtype=torch.bfloat16) * 0.5,
    )
    kw: dict[str, Any] = {}
    if D == "h":
        kw["D"] = rn(H)
    elif D == "hp":
        kw["D"] = rn(H, P)
    if z:
        kw["z"] = rn(Bz, L, H, P, dtype=torch.bfloat16)
    if bias:
        kw["dt_bias"] = rn(H) * 0.5
    if init:
        kw["initial_states"] = rn(Bz, H, P, N)
    return t, kw

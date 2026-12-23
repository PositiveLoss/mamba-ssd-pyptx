"""Each pyptx kernel against its PyTorch stage reference, in isolation."""
import pytest
import torch

from mamba_ssd_pyptx import (build_bmm_chunk, build_chunk_cumsum, build_chunk_scan,
                             build_chunk_state, build_chunk_state_passing, build_state_passing)
from mamba_ssd_pyptx import reference as R

from conftest import make_inputs, rel_err

SHAPES = [  # (Bz, L, H, P, G, N, Q)
    (2, 256, 4, 64, 1, 64, 64),
    (1, 512, 8, 128, 2, 128, 128),
    (2, 512, 3, 64, 3, 256, 256),
]


@pytest.mark.parametrize("softplus,bias,limit", [(False, False, (0.0, float("inf"))),
                                                 (True, True, (0.0, float("inf"))),
                                                 (True, False, (0.01, 0.5))])
@pytest.mark.parametrize("Q,H", [(64, 4), (128, 5), (256, 8)])
def test_chunk_cumsum(Q, H, softplus, bias, limit):
    t, kw = make_inputs(L=2 * Q, H=H, bias=bias, dt_scale=4.0)
    k = build_chunk_cumsum(2, 2 * Q, H, Q, has_bias=bias, softplus=softplus,
                           dt_min=limit[0], dt_max=limit[1], L_valid=2 * Q)
    args = (t["dt"], t["A"]) + ((kw["dt_bias"],) if bias else ())
    dt_out, dA = k(*args)
    dt_ref, dA_ref = R.chunk_cumsum_stage_ref(t["dt"], t["A"], Q, kw.get("dt_bias"), softplus, limit)
    torch.testing.assert_close(dt_out, dt_ref, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(dA, dA_ref, rtol=1e-4, atol=1e-4)


def test_chunk_cumsum_masks_padding():
    t, _ = make_inputs(L=128, H=4)
    k = build_chunk_cumsum(2, 128, 4, 64, has_bias=False, softplus=True, dt_min=0.0,
                           dt_max=float("inf"), L_valid=100)
    dt_out, dA = k(t["dt"], t["A"])
    flat = dt_out.permute(0, 1, 2, 3).reshape(2, 4, 128)
    assert torch.all(flat[..., 100:] == 0)
    assert torch.all(flat[..., :100] > 0)


@pytest.mark.parametrize("shape", SHAPES)
def test_bmm_chunk(shape):
    Bz, L, H, P, G, N, Q = shape
    t, _ = make_inputs(Bz, L, H, P, G, N)
    CB = build_bmm_chunk(Bz, L, G, N, Q)(t["C"], t["B"])
    ref = R.bmm_chunk_stage_ref(t["C"], t["B"], Q)
    torch.testing.assert_close(CB, ref, rtol=1e-4, atol=1e-4)


def _dt_dA(t, Q, H):
    return R.chunk_cumsum_stage_ref(t["dt"], t["A"], Q, None, True)


@pytest.mark.parametrize("shape", SHAPES)
def test_chunk_state(shape):
    Bz, L, H, P, G, N, Q = shape
    t, _ = make_inputs(Bz, L, H, P, G, N)
    dt_out, dA = _dt_dA(t, Q, H)
    states = build_chunk_state(Bz, L, H, P, G, N, Q)(t["B"], t["x"], dt_out.contiguous(), dA.contiguous())
    ref = R.chunk_state_stage_ref(t["B"], t["x"], dt_out, dA)
    assert rel_err(states, ref) < 2e-3


@pytest.mark.parametrize("init", [False, True])
@pytest.mark.parametrize("NC", [1, 4, 8, 12, 33])
def test_state_passing(NC, init):
    Bz, H, P, N, Q = 2, 3, 64, 64, 64
    g = torch.Generator(device="cuda").manual_seed(NC)
    states = torch.randn(Bz, NC, H, P, N, device="cuda", generator=g)
    dA = -torch.rand(Bz, H, NC, Q, device="cuda", generator=g).cumsum(-1) * 0.05
    init_t = torch.randn(Bz, H, P, N, device="cuda", generator=g) if init else None
    k = build_state_passing(Bz, NC, H, P * N, Q, has_init=init)
    args = (states.view(Bz, NC, H, P * N), dA) + ((init_t.view(Bz, H, P * N),) if init else ())
    prev, final = k(*args)
    prev_ref, final_ref = R.state_passing_stage_ref(states, dA, init_t)
    assert prev.dtype == torch.bfloat16
    torch.testing.assert_close(prev.view_as(prev_ref).float(), prev_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(final.view_as(final_ref), final_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("D,z", [(None, False), ("hp", False), ("h", True)])
@pytest.mark.parametrize("shape", SHAPES)
def test_chunk_scan(shape, D, z):
    Bz, L, H, P, G, N, Q = shape
    t, kw = make_inputs(Bz, L, H, P, G, N, D=D, z=z)
    dt_out, dA = _dt_dA(t, Q, H)
    NC = L // Q
    CB = R.bmm_chunk_stage_ref(t["C"], t["B"], Q)
    g = torch.Generator(device="cuda").manual_seed(1)
    prev = torch.randn(Bz, NC, H, P, N, device="cuda", generator=g).bfloat16()
    extra = []
    Dm = None
    if D is not None:
        Dm = kw["D"] if kw["D"].dim() == 2 else kw["D"][:, None].expand(H, P)
        extra.append(Dm.contiguous())
    if z:
        extra.append(kw["z"])
    k = build_chunk_scan(Bz, L, H, P, G, N, Q, has_D=D is not None, has_z=z)
    res = k(CB, t["x"], dt_out.contiguous(), dA.contiguous(), t["C"], prev, *extra)
    out, out_x = res if z else (res, None)
    ref, ref_x = R.chunk_scan_stage_ref(CB, t["x"], dt_out, dA, t["C"], prev, D=Dm, z=kw.get("z"))
    assert rel_err(out, ref) < 8e-3
    if z:
        assert rel_err(out_x, ref_x) < 8e-3


@pytest.mark.parametrize("init", [False, True])
@pytest.mark.parametrize("shape", SHAPES + [(1, 64 * 7, 2, 64, 1, 64, 64)],   # odd chunk count
                         ids=lambda s: "x".join(map(str, s)))
def test_chunk_state_passing_fused(shape, init):
    """Fused stages 3+4 == chunk_state followed by state_passing."""
    Bz, L, H, P, G, N, Q = shape
    NC = L // Q
    t, kw = make_inputs(Bz, L, H, P, G, N, init=init)
    dt_out, dA = _dt_dA(t, Q, H)
    dt_out, dA = dt_out.contiguous(), dA.contiguous()
    init_t = kw.get("initial_states")
    k = build_chunk_state_passing(Bz, L, H, P, G, N, Q, has_init=init)
    prev, final = k(t["B"], t["x"], dt_out, dA, *([init_t] if init else []))
    states = R.chunk_state_stage_ref(t["B"], t["x"], dt_out, dA)
    prev_ref, final_ref = R.state_passing_stage_ref(states, dA, init_t)
    assert prev.dtype == torch.bfloat16 and prev.shape == prev_ref.shape
    assert rel_err(prev, prev_ref) < 5e-3
    assert rel_err(final, final_ref) < 2e-3

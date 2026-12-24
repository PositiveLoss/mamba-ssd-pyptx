"""Backward kernels: each stage vs reference_bwd, and the assembled gradients vs autograd."""
from typing import Any

import pytest
import torch
from conftest import make_inputs, rel_err
from einops import rearrange

import mamba_ssd.reference_bwd as RB
from mamba_ssd import (
    build_dbc_bwd,
    build_dcb_bwd,
    build_dt_bwd,
    build_dx_bwd,
    build_dy_bwd,
    build_state_passing_bwd,
    mamba_chunk_scan_combined,
    ssd_forward,
)
from mamba_ssd.reference import process_dt, ssd_ref

SHAPES = [  # Bz, L, H, P, G, N, Q
    (2, 256, 4, 64, 1, 64, 64),
    (1, 384, 4, 128, 2, 128, 128),
    (1, 512, 6, 64, 2, 256, 256),
    (1, 256, 3, 192, 1, 64, 128),
    (1, 64 * 5, 2, 64, 1, 64, 64),          # odd chunk count
]
def ids(shape):
    return "x".join(map(str, shape))


def _setup(shape, seed=0, **opts):
    Bz, L, H, P, G, N, Q = shape
    t, kw = make_inputs(Bz, L, H, P, G, N, seed=seed, **opts)
    _, _, im = ssd_forward(**t, chunk_size=Q, dt_softplus=True, return_intermediates=True, **kw)
    g = torch.Generator(device="cuda").manual_seed(seed + 7)
    dy = torch.randn(Bz, L, H, P, device="cuda", generator=g).bfloat16()
    dfin = torch.randn(Bz, H, P, N, device="cuda", generator=g)
    return t, kw, im, dy, dfin


@pytest.mark.parametrize("variant", [{}, {"nt": 32}, {"xb": 2, "min_ctas": 0}, {"xb": 1, "min_ctas": 2}],
                         ids=["default", "nt32", "xb2", "xb1"])
@pytest.mark.parametrize("dfinal", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=ids)
def test_state_passing_bwd(shape, dfinal, variant):
    Bz, L, H, P, G, N, Q = shape
    t, _, im, dy, dfin = _setup(shape)
    a, prev = im["dA_cumsum"], im["states"]
    ddA = torch.zeros_like(a)
    if variant.get("xb") == 2 and Q == 256:
        pytest.skip("two Q=256 dy buffers exceed the 99 KB shared-memory limit")
    Gn, dinit = build_state_passing_bwd(Bz, L, H, P, G, N, Q, has_dfinal=dfinal, **variant)(
        t["C"], dy, a, prev, *([dfin] if dfinal else []), ddA)
    Gr, dir_, dlr = RB.state_passing_bwd_ref(dy, t["C"], a, prev, dfin if dfinal else None)
    assert rel_err(Gn, Gr) < 5e-3 and rel_err(dinit, dir_) < 5e-3
    assert rel_err(ddA[..., -1], dlr) < 1e-2 and ddA[..., :-1].abs().max() == 0


@pytest.mark.parametrize("dD", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=ids)
def test_dcb_bwd(shape, dD):
    Bz, L, H, P, G, N, Q = shape
    t, _, im, dy, _ = _setup(shape)
    a, d, CB = im["dA_cumsum"], im["dt"], im["CB"]
    HPG = H // G
    HS = 2 if HPG % 2 == 0 else 1
    dCB, ddA, ddt = torch.zeros_like(CB), torch.zeros_like(a), torch.zeros_like(a)
    dDt = torch.zeros(H, P, device="cuda")
    build_dcb_bwd(Bz, L, H, P, G, Q, HS=HS, has_dD=dD)(dy, t["x"], d, a, CB, dCB, ddA, ddt,
                                                        *([dDt] if dD else []))
    r = RB.dcb_ref(dy, t["x"], d, a, CB)
    assert rel_err(dCB, r[0]) < 1e-5 and rel_err(ddA, r[1]) < 1e-5 and rel_err(ddt, r[2]) < 1e-5
    if dD:
        assert rel_err(dDt, (dy.float() * t["x"].float()).sum((0, 1))) < 1e-5


@pytest.mark.parametrize("D", [None, "h", "hp"])
@pytest.mark.parametrize("shape", SHAPES, ids=ids)
def test_dx_bwd(shape, D):
    Bz, L, H, P, G, N, Q = shape
    t, kw, im, dy, dfin = _setup(shape, D=D)
    a, d, CB, prev = im["dA_cumsum"], im["dt"], im["CB"], im["states"]
    Gn, _ = build_state_passing_bwd(Bz, L, H, P, G, N, Q, has_dfinal=True)(
        t["C"], dy, a, prev, dfin, torch.zeros_like(a))
    Dv = kw.get("D")
    extra = [] if Dv is None else [(Dv.float() if Dv.dim() == 2 else Dv.float()[:, None].expand(H, P)).contiguous()]
    dx = build_dx_bwd(Bz, L, H, P, G, N, Q, has_D=Dv is not None)(dy, t["B"], Gn, CB, d, a, *extra)
    assert rel_err(dx, RB.dx_ref(dy, t["x"], d, a, CB, t["B"], Gn, Dv)) < 5e-3


@pytest.mark.parametrize("shape", SHAPES, ids=ids)
def test_dC_dB_bwd(shape):
    Bz, L, H, P, G, N, Q = shape
    t, _, im, dy, dfin = _setup(shape)
    a, d, CB, prev = im["dA_cumsum"], im["dt"], im["CB"], im["states"]
    Gn, _ = build_state_passing_bwd(Bz, L, H, P, G, N, Q, has_dfinal=True)(
        t["C"], dy, a, prev, dfin, torch.zeros_like(a))
    dCB = RB.dcb_ref(dy, t["x"], d, a, CB)[0].contiguous()
    ddA = torch.zeros_like(a)
    dC = build_dbc_bwd(Bz, L, H, P, G, N, Q, mode="C")(dy, prev, t["C"], t["B"], dCB, d, a, ddA)
    dCr, ddAr = RB.dC_ref(dy, a, prev, t["C"], dCB, t["B"])
    assert rel_err(dC, dCr) < 5e-3 and rel_err(ddA, ddAr) < 1e-5
    ddA, ddt = torch.zeros_like(a), torch.zeros_like(a)
    dB = build_dbc_bwd(Bz, L, H, P, G, N, Q, mode="B")(t["x"], Gn, t["B"], t["C"], dCB, d, a, ddA, ddt)
    dBr, ddAr, ddtr = RB.dB_ref(t["x"], d, a, Gn, t["B"], dCB, t["C"])
    assert rel_err(dB, dBr) < 5e-3 and rel_err(ddA, ddAr) < 1e-5 and rel_err(ddt, ddtr) < 1e-5


@pytest.mark.parametrize("has_z,has_D", [(True, True), (True, False), (False, True)])
def test_dy_bwd(has_z, has_D):
    Bz, L, H, P = 2, 256, 4, 64
    g = torch.Generator(device="cuda").manual_seed(3)
    dout, z, ox, x = (torch.randn(Bz, L, H, P, device="cuda", generator=g).bfloat16() for _ in range(4))
    dD = torch.zeros(H, P, device="cuda")
    k = build_dy_bwd(Bz, L, H, P, has_z=has_z, has_D=has_D, rows_per_cta=32)
    res = k(dout, *([z, ox] if has_z else []), *([x, dD] if has_D else []))
    dyr, dzr = RB.dy_dz_ref(dout, ox, z if has_z else None)
    if has_z:
        assert rel_err(res[0], dyr) < 5e-3 and rel_err(res[1], dzr) < 5e-3
    if has_D:
        assert rel_err(dD, (dyr * x.float()).sum((0, 1))) < 1e-5


@pytest.mark.parametrize("bias,softplus,lim,Lv", [
    (True, True, (0.0, float("inf")), 256), (False, True, (0.05, 0.5), 200), (True, False, (0.0, 1.0), 256)])
def test_dt_bwd(bias, softplus, lim, Lv):
    Bz, L, H, Q = 2, 256, 4, 64
    NC = L // Q
    g = torch.Generator(device="cuda").manual_seed(4)
    ddA = torch.randn(Bz, H, NC, Q, device="cuda", generator=g)
    ddt = torch.randn_like(ddA)
    raw = torch.randn(Bz, L, H, device="cuda", generator=g) * 2
    if not softplus:
        raw = raw.abs() * 0.4
    A = -torch.rand(H, device="cuda", generator=g) - 0.5
    b_ = torch.randn(H, device="cuda", generator=g) * 0.5
    d = process_dt(raw, b_ if bias else None, softplus, lim) * (torch.arange(L, device="cuda") < Lv)[None, :, None]
    d = rearrange(d, "b (c l) h -> b h c l", l=Q).contiguous()
    dA, db = torch.zeros(H, device="cuda"), torch.zeros(H, device="cuda")
    k = build_dt_bwd(Bz, L, H, Q, has_bias=bias, softplus=softplus, dt_min=lim[0], dt_max=lim[1], L_valid=Lv)
    out = k(ddA, ddt, d, raw, A, *([b_] if bias else []), dA, *([db] if bias else []))
    gr, dAr, dbr = RB.dt_bwd_ref(ddA, ddt, raw[:, :Lv], A, d, Q, b_ if bias else None, softplus, lim)
    assert rel_err(out[:, :Lv], gr) < 1e-5 and rel_err(dA, dAr) < 1e-5
    assert out[:, Lv:].abs().max().item() == 0 if Lv < L else True
    if bias:
        assert rel_err(db, dbr) < 1e-5


def test_stage_reference_matches_autograd():
    """The decomposition the kernels implement is exact (fp32 vs autograd)."""
    Bz, L, H, P, G, N, Q = 1, 200, 4, 64, 2, 64, 64
    t, kw = make_inputs(Bz, L, H, P, G, N, D="hp", z=True, bias=True, init=True)
    leaves = {k: v.detach().float().requires_grad_() for k, v in {**t, **kw}.items()}
    out, fin = ssd_ref(**leaves, chunk_size=Q, dt_softplus=True)
    g = torch.Generator(device="cuda").manual_seed(1)
    dout, dfin = torch.randn(out.shape, device="cuda", generator=g), torch.randn(fin.shape, device="cuda", generator=g)
    grads = torch.autograd.grad([out, fin], list(leaves.values()), [dout, dfin])
    mine = RB.ssd_bwd_ref(dout, dfin, **{k: v.detach() for k, v in leaves.items()}, chunk_size=Q,
                          dt_softplus=True)
    for k, gr in zip(leaves, grads, strict=True):
        assert rel_err(mine[k], gr) < 1e-5, k


E2E = [  # Bz, L, H, P, G, N, Q, opts
    (2, 256, 4, 64, 1, 64, 64, dict(D="h", z=True, bias=True, init=True)),
    (1, 200, 4, 64, 2, 64, 64, dict(D="hp", dt_scale=2.0)),
    (1, 384, 8, 128, 2, 128, 128, dict(z=True, bias=True)),
    (1, 700, 4, 64, 1, 256, 256, dict(D="h", init=True)),
    (2, 512, 6, 192, 3, 64, 128, dict(z=True, D="h", bias=True)),
]


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("case", E2E, ids=lambda c: "x".join(map(str, c[:7])))
def test_gradients_vs_autograd(case, save):
    Bz, L, H, P, G, N, Q, opts = case
    t, kw = make_inputs(Bz, L, H, P, G, N, **opts)
    sp: dict[str, Any] = dict(dt_softplus=True, dt_limit=(0.0, 0.8) if "dt_scale" in opts else (0.0, float("inf")))
    allin = {**t, **kw}
    leaves = {k: v.detach().clone().requires_grad_() for k, v in allin.items()}
    out, fin = mamba_chunk_scan_combined(**leaves, chunk_size=Q, return_final_states=True,
                                       save_intermediates=save, **sp)
    g = torch.Generator(device="cuda").manual_seed(1)
    dout = torch.randn(out.shape, device="cuda", generator=g).bfloat16()
    dfin = torch.randn(fin.shape, device="cuda", generator=g)
    grads = torch.autograd.grad([out, fin], list(leaves.values()), [dout, dfin])
    rl = {k: v.detach().float().requires_grad_() for k, v in allin.items()}
    ro, rf = ssd_ref(**rl, chunk_size=Q, **sp)
    rg = torch.autograd.grad([ro, rf], list(rl.values()), [dout.float(), dfin])
    for k, a, b in zip(leaves, grads, rg, strict=True):
        assert a.dtype == allin[k].dtype and a.shape == allin[k].shape, k
        assert rel_err(a, b) < 1e-2, (k, rel_err(a, b))


def test_out_only_and_partial_grads():
    """final_states unused (dfinal None) and only some inputs requiring grad."""
    Bz, L, H, P, G, N, Q = 1, 256, 4, 64, 1, 64, 64
    t, kw = make_inputs(Bz, L, H, P, G, N, D="h", z=True)
    x = t["x"].clone().requires_grad_()
    B = t["B"].clone().requires_grad_()
    out = mamba_chunk_scan_combined(x, t["dt"], t["A"], B, t["C"], Q, dt_softplus=True, **kw)
    gx, gB = torch.autograd.grad(out.float().square().sum(), [x, B])
    xr = t["x"].float().requires_grad_()
    Br = t["B"].float().requires_grad_()
    outr, _ = ssd_ref(xr, t["dt"], t["A"], Br, t["C"], Q, dt_softplus=True, **kw)
    rx, rB = torch.autograd.grad(outr.square().sum(), [xr, Br])
    assert rel_err(gx, rx) < 1e-2 and rel_err(gB, rB) < 1e-2


def test_reference_backward_option():
    Bz, L, H, P, G, N, Q = 1, 128, 2, 64, 1, 64, 64
    t, kw = make_inputs(Bz, L, H, P, G, N, D="h")
    g = []
    for mode in ("pyptx", "reference"):
        x = t["x"].clone().requires_grad_()
        out = mamba_chunk_scan_combined(x, t["dt"], t["A"], t["B"], t["C"], Q, dt_softplus=True,
                                        backward=mode, **kw)
        g.append(torch.autograd.grad(out.float().sum(), x)[0])
    assert rel_err(g[0], g[1]) < 1e-2


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("gate", [False, True])
def test_save_intermediates(fused, gate, monkeypatch):
    """Reuse the actual forward tensors, including padded states. Fused CB needs one GEMM."""
    import mamba_ssd.ssd_bwd as bwd

    t, kw = make_inputs(1, 145, 4, 64, 2, 128, seed=39, D="hp", z=gate, bias=True, init=True)
    inputs = {k: v.requires_grad_() for k, v in {**t, **kw}.items()}
    opts: dict[str, Any] = dict(chunk_size=128, dt_softplus=True, dt_limit=(0.01, 1.0), return_final_states=True)
    args = list(inputs.values())
    out0, fin0 = mamba_chunk_scan_combined(**inputs, **opts, fuse_cb=fused)
    gen = torch.Generator(device="cuda").manual_seed(74)
    go = torch.randn(out0.shape, device="cuda", generator=gen).bfloat16()
    gf = torch.randn(fin0.shape, device="cuda", generator=gen)
    ref = torch.autograd.grad([out0, fin0], args, [go, gf])
    calls = []
    bmm = bwd.build_bmm_chunk

    def counted(*a, **k):
        calls.append("CB")
        return bmm(*a, **k)

    def unexpected(*a, **k):
        pytest.fail("backward recomputed a saved intermediate")

    monkeypatch.setattr(bwd, "build_bmm_chunk", counted)
    monkeypatch.setattr(bwd, "build_chunk_cumsum", unexpected)
    monkeypatch.setattr(bwd, "build_chunk_state_passing", unexpected)
    out, fin = mamba_chunk_scan_combined(**inputs, **opts, fuse_cb=fused, save_intermediates=True)
    assert torch.equal(out0, out) and torch.equal(fin0, fin)
    cur = torch.autograd.grad([out, fin], args, [go, gf])
    assert calls == (["CB"] if fused else [])
    for name, actual, expected in zip(inputs, cur, ref, strict=True):
        assert rel_err(actual, expected) < 1e-4, name


@pytest.mark.parametrize("use_cache", [False, True])
def test_save_intermediates_final_only(use_cache):
    t, kw = make_inputs(1, 201, 4, 64, 1, 128, z=True, init=True, seed=317)
    x = t["x"].requires_grad_()
    _, fin = mamba_chunk_scan_combined(**t, **kw, chunk_size=64, dt_softplus=True,
                                       return_final_states=True, save_intermediates=use_cache)
    dx = torch.autograd.grad(fin.sum(), x)[0]
    _, rf = ssd_ref(**t, **kw, chunk_size=64, dt_softplus=True)
    assert rel_err(dx, torch.autograd.grad(rf.sum(), x)[0]) < 1e-2


@pytest.mark.parametrize("shape", SHAPES, ids=ids)
def test_scalar_D_trace(shape):
    """Include multiple P tiles, odd head counts and head splits."""
    b, length, h, p, g, _, q = shape
    t, _, im, dy, _ = _setup(shape)
    a, d, cb = im["dA_cumsum"], im["dt"], im["CB"]
    dd = torch.zeros(h, device="cuda")
    hs = 2 if (h // g) % 2 == 0 else 1
    build_dcb_bwd(b, length, h, p, g, q, HS=hs, has_dD=True, scalar_D=True)(
        dy, t["x"], d, a, cb, torch.zeros_like(cb), torch.zeros_like(a), torch.zeros_like(a), dd)
    ref = (dy.double() * t["x"].double()).sum((0, 1, 3))
    assert rel_err(dd, ref) < 1e-5


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("gate,want_z", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("q,length,fuse", [(64, 37, False), (128, 384, True), (256, 511, False)])
def test_x_path(save, gate, want_z, q, length, fuse, monkeypatch):
    """Compare dx and optional dz bitwise to full BPTT. Never call unrelated stages."""
    import mamba_ssd.ssd_bwd as bwd

    t, kw = make_inputs(2, length, 4, 128, 2, 128, seed=52, D="hp", z=gate, bias=True, init=True)
    full = {k: v.requires_grad_() for k, v in {**t, **kw}.items()}
    opts: dict[str, Any] = dict(chunk_size=q, dt_softplus=True, dt_limit=(0.01, 2.0),
                                fuse_cb=fuse, return_final_states=True)
    y0, f0 = mamba_chunk_scan_combined(**full, **opts)
    go, gf = torch.randn_like(y0), torch.randn_like(f0)
    ref = torch.autograd.grad((y0, f0), list(full.values()), (go, gf))
    target = ("x", "z") if want_z else ("x",)
    wanted = {k: v.detach().requires_grad_(k in target) for k, v in full.items()}

    def unused(*args, **kwargs):
        pytest.fail("unexpected launch for frozen coefficients")

    for name in ("build_chunk_state_passing", "build_dcb_bwd", "build_dbc_bwd", "build_dt_bwd"):
        monkeypatch.setattr(bwd, name, unused)
    y, f = mamba_chunk_scan_combined(**wanted, **opts, save_intermediates=save)
    assert torch.equal(y, y0) and torch.equal(f, f0)
    cur = torch.autograd.grad((y, f), [wanted[k] for k in target], (go, gf))
    for k, a in zip(target, cur, strict=True):
        assert torch.equal(a, ref[list(full).index(k)])


@pytest.mark.parametrize("length", [128, 129])
def test_cached_strided_views(length):
    t, kw = make_inputs(2, length, 4, 64, 2, 64, D="h", z=True, bias=True)
    joined = torch.cat((t["x"], kw["z"]), dim=-1).requires_grad_()
    t["x"], kw["z"] = joined.chunk(2, dim=-1)
    assert not t["x"].is_contiguous()
    t["dt"].requires_grad_()
    grad = torch.randn_like(t["x"])

    def run(save):
        y = mamba_chunk_scan_combined(**t, **kw, chunk_size=128, dt_softplus=True, save_intermediates=save)
        return torch.autograd.grad(y, (joined, t["dt"]), grad)

    for actual, expected in zip(run(True), run(False), strict=True):
        assert rel_err(actual, expected) < 1e-4


@pytest.mark.parametrize("shape", SHAPES, ids=ids)
@pytest.mark.parametrize("scalar", [False, True])
def test_compensated_dcb(shape, scalar):
    """The extra product should recover the pre-rounding gate contribution."""
    b, length, h, p, g, _, q = shape
    t, _, im, dout, _ = _setup(shape)
    z = torch.randn(dout.shape, generator=torch.Generator(device="cuda").manual_seed(7),
                    device="cuda").bfloat16()
    k = build_dy_bwd(b, length, h, p, has_z=True, has_D=False, rows_per_cta=32, residual=True)
    dy, _, err = k(dout, z, t["x"])
    ref_dy = dout.float() * torch.nn.functional.silu(z.float())
    assert rel_err(dy.float() + err.float(), ref_dy) < 1e-5
    a, d, cb = im["dA_cumsum"], im["dt"], im["CB"]
    dd = torch.zeros(h, device="cuda")
    hs = 2 if (h // g) % 2 == 0 else 1
    dcb, dda, ddt = torch.zeros_like(cb), torch.zeros_like(a), torch.zeros_like(a)
    build_dcb_bwd(b, length, h, p, g, q, HS=hs, has_dD=scalar, scalar_D=scalar, residual=True)(
        dy, t["x"], d, a, cb, dcb, dda, ddt, *([dd] if scalar else []), err)
    expected = RB.dcb_ref(ref_dy, t["x"], d, a, cb)
    for result, target in zip((dcb, dda, ddt), expected, strict=True):
        assert rel_err(result, target) < 3e-5
    if scalar:
        assert rel_err(dd, (ref_dy * t["x"].float()).sum((0, 1, 3))) < 3e-5

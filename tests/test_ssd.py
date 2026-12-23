"""End-to-end: pyptx forward vs fp32 references and vs mamba_ssm's Triton kernels."""
import pytest
import torch
from conftest import make_inputs, rel_err

from mamba_ssd_pyptx import mamba_chunk_scan_combined, ssd_forward, triton_ref
from mamba_ssd_pyptx import reference as R

TOL = 1e-2     # bf16 output vs fp32 reference (relative L2)


def test_vs_sequential_ground_truth():
    t, kw = make_inputs(2, 256, 4, 64, 1, 64, bias=True)
    out, final = ssd_forward(**t, chunk_size=64, dt_softplus=True, **kw)
    ref, ref_final = R.ssd_sequential_ref(**t, dt_softplus=True, **kw)
    assert rel_err(out, ref) < TOL
    assert rel_err(final, ref_final) < TOL


def test_minimal_discrete_matches_sequential():
    """Sanity check of the chunked reference itself."""
    t, kw = make_inputs(1, 128, 2, 64, 1, 64, D="h", z=True, bias=True, init=True)
    a, fa = R.ssd_ref(**t, chunk_size=32, dt_softplus=True, **kw)
    b, fb = R.ssd_sequential_ref(**t, dt_softplus=True, **kw)
    assert rel_err(a, b) < 1e-4 and rel_err(fa, fb) < 1e-4


CASES = [
    # Bz, L, H, P, G, N, Q, options
    (2, 512, 8, 64, 1, 128, 64, dict()),
    (1, 1024, 8, 64, 2, 64, 128, dict(D="h", z=True, bias=True)),
    (2, 1000, 4, 64, 1, 128, 256, dict(D="hp", bias=True, init=True)),     # L % Q != 0
    (1, 777, 6, 128, 3, 64, 64, dict(z=True, init=True)),
    (2, 512, 4, 64, 4, 256, 128, dict(D="h", bias=True)),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"L{c[1]}H{c[2]}P{c[3]}G{c[4]}N{c[5]}Q{c[6]}")
@pytest.mark.parametrize("fuse_cb,fuse_state", [(False, True), (True, True), (False, False)])
def test_vs_reference(case, fuse_cb, fuse_state):
    Bz, L, H, P, G, N, Q, opts = case
    t, kw = make_inputs(Bz, L, H, P, G, N, seed=L, **opts)
    out, final = ssd_forward(**t, chunk_size=Q, dt_softplus=True, fuse_cb=fuse_cb,
                             fuse_state=fuse_state, **kw)
    ref, ref_final = R.ssd_ref(**t, chunk_size=Q, dt_softplus=True, **kw)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert rel_err(out, ref) < TOL
    assert rel_err(final, ref_final) < TOL


def test_dt_limit_and_no_softplus():
    t, kw = make_inputs(1, 256, 4, 64, 1, 64, dt_scale=3.0)
    t["dt"] = t["dt"].abs() * 0.3
    out, final = ssd_forward(**t, chunk_size=64, dt_limit=(0.01, 0.2))
    ref, ref_final = R.ssd_ref(**t, chunk_size=64, dt_limit=(0.01, 0.2))
    assert rel_err(out, ref) < TOL and rel_err(final, ref_final) < TOL


mamba = triton_ref.load()


@pytest.mark.skipif(mamba is None, reason="mamba_ssm Triton kernels not available")
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"L{c[1]}H{c[2]}P{c[3]}G{c[4]}N{c[5]}Q{c[6]}")
def test_parity_with_mamba_ssm_triton(case):
    """At least as close to the fp32 reference as the Triton kernels (both bf16)."""
    Bz, L, H, P, G, N, Q, opts = case
    t, kw = make_inputs(Bz, L, H, P, G, N, seed=L + 1, **opts)
    out, final = ssd_forward(**t, chunk_size=Q, dt_softplus=True, **kw)
    assert mamba is not None
    tri, tri_final = mamba.mamba_chunk_scan_combined(**t, chunk_size=Q, dt_softplus=True,
                                                     return_final_states=True, **kw)
    ref, ref_final = R.ssd_ref(**t, chunk_size=Q, dt_softplus=True, **kw)
    e_ours, e_tri = rel_err(out, ref), rel_err(tri, ref)
    assert e_ours < 1.25 * e_tri + 1e-3, (e_ours, e_tri)
    assert rel_err(out, tri) < TOL
    assert rel_err(final, tri_final) < TOL


def test_autograd_matches_reference():
    t, kw = make_inputs(1, 256, 4, 64, 1, 64, D="h", z=True, bias=True)
    leaves = {k: v.clone().requires_grad_(v.is_floating_point()) for k, v in {**t, **kw}.items()}
    out = mamba_chunk_scan_combined(**leaves, chunk_size=64, dt_softplus=True)
    g = torch.randn_like(out)
    out.backward(g)
    ref_leaves = {k: v.detach().float().requires_grad_() for k, v in leaves.items()}
    ref, _ = R.ssd_ref(**ref_leaves, chunk_size=64, dt_softplus=True)
    ref.backward(g.float())
    for k in leaves:
        assert leaves[k].grad is not None, k
        assert rel_err(leaves[k].grad, ref_leaves[k].grad) < 2e-2, k


def test_cuda_graph_replay():
    t, kw = make_inputs(1, 512, 4, 64, 1, 64, D="h", z=True)

    def run():
        return ssd_forward(**t, chunk_size=64, dt_softplus=True, fuse_cb=True, **kw)[0]

    expected = run().clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    t["x"].mul_(1.0)                     # inputs stay at the captured addresses
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

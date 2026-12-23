"""Kernel reuse across sequence lengths, and the disk cache of traced PTX (mamba_ssd/_cache.py)."""
import pytest
import torch
from conftest import make_inputs, rel_err

import mamba_ssd
from mamba_ssd import _cache, mamba_chunk_scan_combined
from mamba_ssd import reference as R

BUILDERS = [getattr(mamba_ssd, n) for n in mamba_ssd.__all__ if n.startswith("build_")]


def fwd_bwd(L, *, dt_limit=(0.0, float("inf")), softplus=True, seed=0):
    t, kw = make_inputs(1, L, 4, 64, 1, 64, D="h", z=True, bias=True, seed=seed)
    leaves = {k: v.clone().requires_grad_(v.is_floating_point()) for k, v in {**t, **kw}.items()}
    out = mamba_chunk_scan_combined(**leaves, chunk_size=64, dt_softplus=softplus, dt_limit=dt_limit)
    g = torch.randn_like(out)
    out.backward(g)
    ref_leaves = {k: v.detach().float().requires_grad_() for k, v in leaves.items()}
    ref, _ = R.ssd_ref(**ref_leaves, chunk_size=64, dt_softplus=softplus, dt_limit=dt_limit)
    ref.backward(g.float())
    return out, ref, leaves, ref_leaves


@pytest.mark.parametrize("softplus", [True, False])
@pytest.mark.parametrize("L", [129, 150, 191])
def test_padded_tail_matches_reference(L, softplus):
    """Lengths that are not a multiple of the chunk: the DT_PAD tail must not change outputs or gradients."""
    out, ref, leaves, ref_leaves = fwd_bwd(L, softplus=softplus, seed=L)
    assert rel_err(out, ref) < 1e-2
    for k in leaves:
        assert rel_err(leaves[k].grad, ref_leaves[k].grad) < 2e-2, k


def test_one_build_per_chunk_count():
    for b in BUILDERS:
        b.cache_clear()
    fwd_bwd(129)
    built = sum(b.cache_info().currsize for b in BUILDERS)
    for L in (130, 150, 191, 192):              # all 3 chunks of 64: nothing new to build
        fwd_bwd(L)
    assert sum(b.cache_info().currsize for b in BUILDERS) == built


def test_dt_min_still_masks_the_tail():
    """With dt_min > 0 the padded tail cannot be made to vanish through dt, so it is masked in the kernels."""
    out, ref, leaves, ref_leaves = fwd_bwd(150, dt_limit=(0.01, 2.0))
    assert rel_err(out, ref) < 1e-2
    for k in leaves:
        assert rel_err(leaves[k].grad, ref_leaves[k].grad) < 2e-2, k


def test_disk_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("MAMBA_SSD_CACHE_DIR", str(tmp_path))
    for b in BUILDERS:
        b.cache_clear()
    before = dict(_cache.stats)
    first, *_ = fwd_bwd(300, seed=3)
    files = sorted(tmp_path.glob("*.json"))
    assert files and _cache.stats["traced"] > before["traced"]

    for b in BUILDERS:                          # a new process would start with no kernels in memory
        b.cache_clear()
    traced = _cache.stats["traced"]
    second, *_ = fwd_bwd(300, seed=3)
    assert _cache.stats["traced"] == traced     # everything came from disk
    assert _cache.stats["loaded"] >= len(files)
    assert sorted(tmp_path.glob("*.json")) == files
    assert torch.equal(first, second)


def test_disk_cache_off(tmp_path, monkeypatch):
    monkeypatch.setenv("MAMBA_SSD_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MAMBA_SSD_DISK_CACHE", "0")
    for b in BUILDERS:
        b.cache_clear()
    fwd_bwd(200)
    assert not list(tmp_path.iterdir())

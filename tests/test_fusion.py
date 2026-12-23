"""K1 · 预处理融合内核的 GPU 测试：与独立 Torch 参考对照。

需要 CUDA；无 GPU 时跳过。
"""

from __future__ import annotations

import pytest
import torch

from flashkernels import reference
from flashkernels.api import Meta
from flashkernels.fusion import fused_prepare_qkv

from helpers import make_cache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def _build(B=3, Hq=4, Hkv=2, D=128, P=8, N=4, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16, device=dev)
    k = torch.randn(B, Hkv, D, dtype=torch.bfloat16, device=dev)
    v = torch.randn(B, Hkv, D, dtype=torch.bfloat16, device=dev)
    q_w = torch.randn(D, dtype=torch.bfloat16, device=dev)
    k_w = torch.randn(D, dtype=torch.bfloat16, device=dev)
    cos, sin = reference.make_rope_tables(D, 64, device=dev)
    positions = torch.tensor([0, 5, 2], dtype=torch.int64, device=dev)
    slots = torch.tensor([0, 13, 5], dtype=torch.int64, device=dev)
    meta = Meta(
        positions=positions,
        block_tables=torch.zeros(B, 1, dtype=torch.int32, device=dev),
        seq_lens=torch.tensor([1, 6, 3], dtype=torch.int32, device=dev),
        slots=slots,
    )
    return dict(q=q, k=k, v=v, q_w=q_w, k_w=k_w, cos=cos, sin=sin, meta=meta,
                P=P, N=N, B=B, Hq=Hq, Hkv=Hkv, D=D)


@needs_cuda
def test_fused_matches_reference() -> None:
    args = _build()
    B, Hq, Hkv, D = args["B"], args["Hq"], args["Hkv"], args["D"]
    N, P = args["N"], args["P"]
    meta = args["meta"]

    cache_ref = make_cache(N, P, Hkv, D, fill=7.0)
    q_out_ref = torch.zeros(B, Hq, D, dtype=torch.bfloat16, device="cuda")
    reference.prepare_qkv(
        args["q"], args["k"], args["v"],
        q_weight=args["q_w"], k_weight=args["k_w"], cos=args["cos"], sin=args["sin"],
        eps=1e-6, meta=meta, cache=cache_ref, q_out=q_out_ref,
    )

    cache_fus = make_cache(N, P, Hkv, D, fill=7.0)
    q_out_fus = torch.zeros(B, Hq, D, dtype=torch.bfloat16, device="cuda")
    fused_prepare_qkv(
        args["q"], args["k"], args["v"],
        q_weight=args["q_w"], k_weight=args["k_w"], cos=args["cos"], sin=args["sin"],
        eps=1e-6, meta=meta, cache=cache_fus, q_out=q_out_fus,
    )

    assert torch.allclose(q_out_fus, q_out_ref, rtol=2e-2, atol=2e-2)
    # V 不经变换，BF16 下必须按位一致
    assert torch.equal(cache_fus.v, cache_ref.v)
    # K 有 FP32 中间量差异，容差内一致
    assert torch.allclose(cache_fus.k, cache_ref.k, rtol=2e-2, atol=2e-2)


@needs_cuda
def test_fused_writes_only_target_slots() -> None:
    args = _build()
    B, Hq, Hkv, D = args["B"], args["Hq"], args["Hkv"], args["D"]
    N, P = args["N"], args["P"]
    cache = make_cache(N, P, Hkv, D, fill=9.0)
    k0 = cache.k.clone()
    v0 = cache.v.clone()
    q_out = torch.zeros(B, Hq, D, dtype=torch.bfloat16, device="cuda")
    fused_prepare_qkv(
        args["q"], args["k"], args["v"],
        q_weight=args["q_w"], k_weight=args["k_w"], cos=args["cos"], sin=args["sin"],
        eps=1e-6, meta=args["meta"], cache=cache, q_out=q_out,
    )
    # 目标物理槽：0 -> (0,0)，13 -> (1,5)，5 -> (0,5)
    target = {(0, 0), (1, 5), (0, 5)}
    changed = set(map(tuple, (cache.k != k0).any(dim=(-1, -2)).nonzero().tolist()))
    assert changed == target
    changed_v = set(map(tuple, (cache.v != v0).any(dim=(-1, -2)).nonzero().tolist()))
    assert changed_v == target


@needs_cuda
def test_fused_skips_padding_slots() -> None:
    torch.manual_seed(1)
    B, Hq, Hkv, D = 4, 4, 2, 128
    dev = "cuda"
    N, P = 2, 8
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16, device=dev)
    k = torch.randn(B, Hkv, D, dtype=torch.bfloat16, device=dev)
    v = torch.randn(B, Hkv, D, dtype=torch.bfloat16, device=dev)
    q_w = torch.randn(D, dtype=torch.bfloat16, device=dev)
    k_w = torch.randn(D, dtype=torch.bfloat16, device=dev)
    cos, sin = reference.make_rope_tables(D, 64, device=dev)
    meta = Meta(
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev),
        block_tables=torch.zeros(B, 1, dtype=torch.int32, device=dev),
        seq_lens=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev),
        slots=torch.tensor([0, -1, 5, -1], dtype=torch.int64, device=dev),
    )
    cache = make_cache(N, P, Hkv, D, fill=3.0)
    k0 = cache.k.clone()
    v0 = cache.v.clone()
    q_out = torch.zeros(B, Hq, D, dtype=torch.bfloat16, device=dev)
    fused_prepare_qkv(
        q, k, v, q_weight=q_w, k_weight=k_w, cos=cos, sin=sin,
        eps=1e-6, meta=meta, cache=cache, q_out=q_out,
    )
    changed = set(map(tuple, (cache.k != k0).any(dim=(-1, -2)).nonzero().tolist()))
    assert changed == {(0, 0), (0, 5)}

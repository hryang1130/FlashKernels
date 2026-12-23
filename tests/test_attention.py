"""K2 · 分页 GQA Decode Attention 的 GPU 测试：与独立 Torch 参考对照。

覆盖跨页、变长、GQA 分组复用与补齐行。需要 CUDA；无 GPU 时跳过。
"""

from __future__ import annotations

import pytest
import torch

from flashkernels import reference
from flashkernels.attention import decode_attention, decode_attention_split_k

from helpers import build_decode_case, make_cache

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


@needs_cuda
@pytest.mark.parametrize("max_len", [1, 7, 8, 9, 17, 33])
def test_decode_attention_matches_reference(max_len) -> None:
    q, meta, cache, k_all, v_all = build_decode_case(
        B=3, Hq=4, Hkv=2, D=128, P=8, N=6, max_len=max_len, seed=max_len
    )
    out = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out)

    out_ref = torch.zeros_like(q)
    reference.decode_attention(q, meta=meta, cache=cache, out=out_ref)

    assert torch.allclose(out, out_ref, rtol=2e-2, atol=2e-2)
    assert not torch.isnan(out).any() and not torch.isinf(out).any()


@needs_cuda
def test_decode_attention_padding_rows_zero() -> None:
    q, meta, cache, k_all, v_all = build_decode_case(
        B=4, Hq=4, Hkv=2, D=128, P=8, N=6, max_len=9, seed=11, with_padding=True
    )
    out = torch.full_like(q, float("nan"))
    decode_attention(q, meta=meta, cache=cache, out=out)
    # seq_len=0 的补齐行必须写零
    for b in range(q.shape[0]):
        if int(meta.seq_lens[b]) == 0:
            assert torch.equal(out[b], torch.zeros_like(out[b]))
    assert not torch.isnan(out).any()


@needs_cuda
def test_decode_attention_gqa_group() -> None:
    # Hq=6, Hkv=2 -> group=3
    q, meta, cache, k_all, v_all = build_decode_case(
        B=2, Hq=6, Hkv=2, D=128, P=8, N=5, max_len=12, seed=5
    )
    out = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out)
    out_ref = torch.zeros_like(q)
    reference.decode_attention(q, meta=meta, cache=cache, out=out_ref)
    assert torch.allclose(out, out_ref, rtol=2e-2, atol=2e-2)


@needs_cuda
def test_decode_attention_does_not_touch_cache() -> None:
    q, meta, cache, k_all, v_all = build_decode_case(B=2, max_len=8, seed=6)
    k0 = cache.k.clone()
    v0 = cache.v.clone()
    out = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out)
    assert torch.equal(cache.k, k0) and torch.equal(cache.v, v0)


@needs_cuda
@pytest.mark.parametrize("splits", [1, 2, 4, 8])
@pytest.mark.parametrize("max_len", [37, 65])
def test_split_k_matches_direct(splits, max_len) -> None:
    B, Hq, Hkv, D, P, N = 2, 4, 2, 128, 8, 16
    q, meta, cache, k_all, v_all = build_decode_case(
        B=B, Hq=Hq, Hkv=Hkv, D=D, P=P, N=N, max_len=max_len,
        seed=splits * 100 + max_len,
    )
    out_direct = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out_direct)

    out_split = torch.zeros_like(q)
    ws = torch.zeros(B, Hq, splits, D + 2, dtype=torch.float32, device="cuda")
    decode_attention_split_k(
        q, meta=meta, cache=cache, out=out_split, workspace=ws, splits=splits
    )
    assert torch.allclose(out_split, out_direct, rtol=2e-2, atol=2e-2)
    assert not torch.isnan(out_split).any()


@needs_cuda
def test_split_k_long_sequence() -> None:
    # 长序列：跨多页，长度非 2 的幂，验证两阶段归并与 direct 对齐
    B, Hq, Hkv, D, P, N = 2, 4, 2, 128, 256, 8
    q, meta, cache, k_all, v_all = build_decode_case(
        B=B, Hq=Hq, Hkv=Hkv, D=D, P=P, N=N, max_len=1025, seed=42,
    )
    out_direct = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out_direct)

    out_split = torch.zeros_like(q)
    ws = torch.zeros(B, Hq, 4, D + 2, dtype=torch.float32, device="cuda")
    decode_attention_split_k(
        q, meta=meta, cache=cache, out=out_split, workspace=ws, splits=4
    )
    assert torch.allclose(out_split, out_direct, rtol=2e-2, atol=2e-2)


@needs_cuda
def test_dispatch_chooses_split_k() -> None:
    from flashkernels.dispatch import choose_decode_path, decode_attention_auto

    short = choose_decode_path(B=2, Hq=4, Hkv=2, D=128, page_size=256, max_seq_len=512)
    assert short.path == "direct" and short.split_k == 1

    long_ = choose_decode_path(B=2, Hq=4, Hkv=2, D=128, page_size=256, max_seq_len=2048)
    assert long_.path == "split_k" and long_.split_k == 2
    assert long_.workspace_bytes == 2 * 4 * 2 * (128 + 2) * 4

    # auto 分发的数值与 direct 对齐
    q, meta, cache, k_all, v_all = build_decode_case(
        B=2, Hq=4, Hkv=2, D=128, P=256, N=8, max_len=2048, seed=7,
    )
    out = torch.zeros_like(q)
    ws = torch.zeros(2, 4, 2, 128 + 2, dtype=torch.float32, device="cuda")
    choice = decode_attention_auto(q, meta=meta, cache=cache, out=out, workspace=ws)
    assert choice.path == "split_k"
    out_ref = torch.zeros_like(q)
    reference.decode_attention(q, meta=meta, cache=cache, out=out_ref)
    assert torch.allclose(out, out_ref, rtol=2e-2, atol=2e-2)

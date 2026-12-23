"""K0 参考实现的独立回归测试。

覆盖 docs/02-flashkernels.md 第 2.3 节的跨页样例、RMSNorm/RoPE 数值、
分页寻址哨兵检查、随机重排，以及分页 GQA Decode Attention 与独立连续参考的对照。

全部用例只依赖 torch（CPU 可跑），不导入 LlmGo。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import pytest

from flashkernels.api import Cache, Meta
from flashkernels.reference import (
    apply_rope,
    decode_attention,
    make_rope_tables,
    prepare_qkv,
    rms_norm,
    store_prefill,
)


# --------------------------------------------------------------------------- #
# 第 2.3 节跨页样例（纯 Python，无 torch 也可运行）
# --------------------------------------------------------------------------- #
def test_doc_sample_addresses() -> None:
    P, N = 256, 4
    block_tables = [[3, 1], [2, 0]]
    seq_lens = [257, 3]
    positions = [n - 1 for n in seq_lens]

    def slot(b, t):
        assert 0 <= t < seq_lens[b]
        page = block_tables[b][t // P]
        assert 0 <= page < N
        return page * P + t % P

    slots = [slot(b, t) for b, t in enumerate(positions)]
    assert positions == [256, 2] and slots == [256, 514]
    assert slot(0, 255) == 1023 and slot(0, 256) == 256
    assert len(set(slots)) == len(slots)


# --------------------------------------------------------------------------- #
# RMSNorm / RoPE 数值
# --------------------------------------------------------------------------- #
def test_rms_norm_matches_formula() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 5, 8, dtype=torch.bfloat16)
    weight = torch.randn(8, dtype=torch.bfloat16)
    eps = 1e-6
    got = rms_norm(x, weight, eps)

    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    expected = weight * (x32 * torch.rsqrt(var + eps)).to(x.dtype)
    assert torch.allclose(got, expected, rtol=1e-2, atol=1e-2)


def test_apply_rope_matches_manual() -> None:
    torch.manual_seed(1)
    B, H, D = 2, 3, 8
    x = torch.randn(B, H, D, dtype=torch.bfloat16)
    positions = torch.tensor([0, 3])
    cos, sin = make_rope_tables(D, 16)
    got = apply_rope(x, positions, cos, sin)

    c = cos[positions].unsqueeze(-2).to(x.dtype)
    s = sin[positions].unsqueeze(-2).to(x.dtype)
    half = D // 2
    rh = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    expected = x * c + rh * s
    assert torch.allclose(got, expected, rtol=1e-2, atol=1e-2)


def test_rope_tables_have_repeated_halves() -> None:
    cos, sin = make_rope_tables(8, 10)
    half = 4
    assert torch.equal(cos[:, :half], cos[:, half:])
    assert torch.equal(sin[:, :half], sin[:, half:])


# --------------------------------------------------------------------------- #
# 分页写：哨兵检查与随机重排
# --------------------------------------------------------------------------- #
def _cache(N=4, P=8, Hkv=2, D=4, fill=7.0) -> Cache:
    k = torch.full((N, P, Hkv, D), fill, dtype=torch.bfloat16)
    v = torch.full((N, P, Hkv, D), fill, dtype=torch.bfloat16)
    return Cache(k=k, v=v)


def test_store_prefill_writes_only_target_slots() -> None:
    torch.manual_seed(2)
    cache = _cache(fill=7.0)
    k0 = cache.k.clone()
    v0 = cache.v.clone()

    # 物理槽 2（页0,offset2）与 12（页1,offset4）
    k_rot = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    v = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    slots = torch.tensor([2, 12])
    store_prefill(k_rot, v, slots=slots, cache=cache)

    # 目标槽被写入
    assert torch.equal(cache.k[0, 2], k_rot[0])
    assert torch.equal(cache.v[0, 2], v[0])
    assert torch.equal(cache.k[1, 4], k_rot[1])
    assert torch.equal(cache.v[1, 4], v[1])
    # 其余位置逐字节不变
    changed_k = (cache.k != k0).any(dim=(-1, -2)).nonzero()
    changed_v = (cache.v != v0).any(dim=(-1, -2)).nonzero()
    assert set(map(tuple, changed_k.tolist())) == {(0, 2), (1, 4)}
    assert set(map(tuple, changed_v.tolist())) == {(0, 2), (1, 4)}


def test_store_prefill_skips_negative_slots() -> None:
    cache = _cache(fill=3.0)
    k0 = cache.k.clone()
    v0 = cache.v.clone()
    k_rot = torch.randn(3, 2, 4, dtype=torch.bfloat16)
    v = torch.randn(3, 2, 4, dtype=torch.bfloat16)
    store_prefill(k_rot, v, slots=torch.tensor([-1, 5, -1]), cache=cache)
    assert torch.equal(cache.k[0, 5], k_rot[1])
    assert torch.equal(cache.v[0, 5], v[1])
    # 槽 0..3 与 6..7 未被触碰（第 0 行是 -1 应跳过）
    mask = torch.ones_like(cache.k, dtype=torch.bool)
    mask[0, 5] = False
    assert torch.equal(cache.k[mask], k0[mask])
    assert torch.equal(cache.v[mask], v0[mask])


def test_random_reorder_matches_logical_order() -> None:
    """随机打乱物理页后，逻辑顺序写入仍落在正确的物理槽。"""
    torch.manual_seed(3)
    P, Hkv, D = 4, 2, 4
    N = 4
    cache = _cache(N=N, P=P, Hkv=Hkv, D=D, fill=0.0)
    # 逻辑 token t 落在页 block_table[t//P]、偏移 t%P
    block_table = torch.tensor([2, 0, 3, 1])
    k_rot = torch.randn(16, Hkv, D, dtype=torch.bfloat16)
    v = torch.randn(16, Hkv, D, dtype=torch.bfloat16)
    slots = torch.tensor(
        [block_table[t // P].item() * P + t % P for t in range(16)]
    )
    store_prefill(k_rot, v, slots=slots, cache=cache)

    for t in range(16):
        page = block_table[t // P].item()
        off = t % P
        assert torch.equal(cache.k[page, off], k_rot[t])
        assert torch.equal(cache.v[page, off], v[t])


# --------------------------------------------------------------------------- #
# prepare_qkv：融合入口
# --------------------------------------------------------------------------- #
def test_prepare_qkv_writes_q_and_kv() -> None:
    torch.manual_seed(4)
    B, Hq, Hkv, D = 3, 4, 2, 8
    cache = _cache(N=2, P=8, Hkv=Hkv, D=D, fill=0.0)
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, D, dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, D, dtype=torch.bfloat16)
    q_weight = torch.randn(D, dtype=torch.bfloat16)
    k_weight = torch.randn(D, dtype=torch.bfloat16)
    cos, sin = make_rope_tables(D, 16)
    meta = Meta(
        positions=torch.tensor([0, 5, 2]),
        block_tables=torch.zeros(B, 1, dtype=torch.int32),
        seq_lens=torch.tensor([1, 6, 3], dtype=torch.int32),
        slots=torch.tensor([0, 13, 5]),
    )
    q_out = torch.zeros(B, Hq, D, dtype=torch.bfloat16)
    prepare_qkv(q, k, v, q_weight=q_weight, k_weight=k_weight, cos=cos, sin=sin,
                eps=1e-6, meta=meta, cache=cache, q_out=q_out)

    # q_out 与独立计算的旋转 Q 一致
    qn = rms_norm(q, q_weight, 1e-6)
    expected_q = apply_rope(qn, meta.positions, cos, sin)
    assert torch.allclose(q_out, expected_q, rtol=1e-2, atol=1e-2)

    # K 写入对应物理槽（slot 13 -> 页1,offset5）
    kn = rms_norm(k, k_weight, 1e-6)
    expected_k = apply_rope(kn, meta.positions, cos, sin)
    assert torch.equal(cache.k[1, 5], expected_k[1])
    assert torch.equal(cache.v[1, 5], v[1])


# --------------------------------------------------------------------------- #
# 分页 Decode Attention：与独立连续参考对照
# --------------------------------------------------------------------------- #
def _logical_kv(cache: Cache, block_tables, seq_lens):
    """按 slot = page*P + offset 逐 token 取出逻辑顺序的 K/V（与 decode_attention
    的 pages.reshape 索引路径不同，用于交叉验证分页逻辑）。"""
    B = block_tables.shape[0]
    P = cache.page_size
    H = cache.num_kv_heads
    D = cache.head_dim
    Lmax = int(seq_lens.max())
    k = torch.zeros(B, Lmax, H, D, dtype=cache.k.dtype, device=cache.k.device)
    v = torch.zeros_like(k)
    for b in range(B):
        L = int(seq_lens[b])
        for t in range(L):
            page = int(block_tables[b, t // P])
            off = t % P
            k[b, t] = cache.k[page, off]
            v[b, t] = cache.v[page, off]
    return k, v


def _contiguous_attention(q, k_all, v_all, seq_lens):
    B, Hq, D = q.shape
    Hkv = k_all.shape[2]
    group = Hq // Hkv
    scale = D ** -0.5
    out = torch.zeros_like(q)
    for b in range(B):
        L = int(seq_lens[b])
        if L == 0:
            continue
        k = k_all[b, :L].repeat_interleave(group, dim=1)  # [L, Hq, D]
        v = v_all[b, :L].repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[b], k).float() * scale
        w = torch.softmax(scores, dim=-1).to(q.dtype)
        out[b] = torch.einsum("hl,lhd->hd", w, v)
    return out


def _build_case(B=3, Hq=4, Hkv=2, D=8, P=4, N=5, seed=7, max_len=9):
    torch.manual_seed(seed)
    cache = _cache(N=N, P=P, Hkv=Hkv, D=D, fill=0.0)
    # 每条序列的页表（随机不重复的物理页）
    M = 4
    block_tables = torch.zeros(B, M, dtype=torch.int32)
    seq_lens = torch.randint(1, max_len + 1, (B,)).to(torch.int32)
    for b in range(B):
        pages = torch.randperm(N)[:M]
        block_tables[b] = pages
    # 写满所有物理页，再按逻辑顺序把 K/V 放到对应槽
    k_all = torch.randn(B, max_len, Hkv, D, dtype=torch.bfloat16)
    v_all = torch.randn(B, max_len, Hkv, D, dtype=torch.bfloat16)
    for b in range(B):
        L = int(seq_lens[b])
        for t in range(L):
            page = int(block_tables[b, t // P])
            off = t % P
            cache.k[page, off] = k_all[b, t]
            cache.v[page, off] = v_all[b, t]
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16)
    meta = Meta(
        positions=torch.zeros(B, dtype=torch.int64),
        block_tables=block_tables,
        seq_lens=seq_lens,
        slots=None,
    )
    return q, meta, cache, k_all, v_all


@pytest.mark.parametrize("max_len", [3, 4, 5, 9, 13])  # 跨页与不跨页
def test_decode_attention_matches_contiguous(max_len):
    q, meta, cache, k_all, v_all = _build_case(max_len=max_len)
    out = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out)

    logical_k, logical_v = _logical_kv(cache, meta.block_tables, meta.seq_lens)
    expected = _contiguous_attention(q, logical_k, logical_v, meta.seq_lens)
    assert torch.allclose(out, expected, rtol=2e-2, atol=2e-2)
    assert not torch.isnan(out).any() and not torch.isinf(out).any()


def test_decode_attention_padding_rows_zero() -> None:
    torch.manual_seed(8)
    B, Hq, Hkv, D, P, N = 4, 4, 2, 8, 4, 5
    cache = _cache(N=N, P=P, Hkv=Hkv, D=D, fill=0.0)
    block_tables = torch.zeros(B, 2, dtype=torch.int32)
    seq_lens = torch.tensor([5, 0, 3, 0], dtype=torch.int32)
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16)
    meta = Meta(
        positions=torch.zeros(B, dtype=torch.int64),
        block_tables=block_tables,
        seq_lens=seq_lens,
        slots=None,
    )
    out = torch.full((B, Hq, D), float("nan"), dtype=torch.bfloat16)
    decode_attention(q, meta=meta, cache=cache, out=out)
    # 补齐行（seq_len=0）必须写零且无 NaN
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    assert torch.equal(out[3], torch.zeros_like(out[3]))
    assert not torch.isnan(out).any()


def test_decode_attention_gqa_group_reuse() -> None:
    """Hq=4, Hkv=2：同组两个 Q 头读同一 KV 头。"""
    torch.manual_seed(9)
    B, Hq, Hkv, D, P, N = 2, 4, 2, 8, 4, 3
    cache = _cache(N=N, P=P, Hkv=Hkv, D=D, fill=0.0)
    block_tables = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    seq_lens = torch.tensor([6, 4], dtype=torch.int32)
    # 写入逻辑 KV
    for b in range(B):
        L = int(seq_lens[b])
        for t in range(L):
            page = int(block_tables[b, t // P])
            off = t % P
            cache.k[page, off] = torch.randn(Hkv, D, dtype=torch.bfloat16) * 0.5
            cache.v[page, off] = torch.randn(Hkv, D, dtype=torch.bfloat16) * 0.5
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16)
    meta = Meta(
        positions=torch.zeros(B, dtype=torch.int64),
        block_tables=block_tables,
        seq_lens=seq_lens,
        slots=None,
    )
    out = torch.zeros_like(q)
    decode_attention(q, meta=meta, cache=cache, out=out)

    logical_k, logical_v = _logical_kv(cache, block_tables, seq_lens)
    expected = _contiguous_attention(q, logical_k, logical_v, seq_lens)
    assert torch.allclose(out, expected, rtol=2e-2, atol=2e-2)


def test_capabilities_report() -> None:
    from flashkernels.api import capabilities

    cap = capabilities()
    assert cap["interface_version"] == "v1"
    assert cap["package_version"] == "0.1.0"
    assert "torch" in cap and "cuda_available" in cap and "triton" in cap

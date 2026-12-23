"""GPU 测试共享工具（独立于 reference，避免测试之间相互 import）。"""

from __future__ import annotations

import torch

from flashkernels.api import Cache


def make_cache(
    N: int,
    P: int,
    Hkv: int,
    D: int,
    fill: float = 0.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Cache:
    return Cache(
        k=torch.full((N, P, Hkv, D), fill, dtype=dtype, device=device),
        v=torch.full((N, P, Hkv, D), fill, dtype=dtype, device=device),
    )


def write_sequence(cache: Cache, block_table: torch.Tensor, seq_len: int,
                   k_data: torch.Tensor, v_data: torch.Tensor) -> None:
    """把 k_data/v_data [seq_len, Hkv, D] 按 block_table 写入 cache 的逻辑位置。"""
    P = cache.page_size
    for t in range(seq_len):
        page = int(block_table[t // P])
        off = t % P
        cache.k[page, off] = k_data[t]
        cache.v[page, off] = v_data[t]


def build_decode_case(B=3, Hq=4, Hkv=2, D=128, P=8, N=5, max_len=17, seed=0,
                      device="cuda", with_padding=False):
    """构造一次 decode：随机页表 + 逻辑 K/V 写入 + 随机 Q。

    返回 (q, meta, cache, k_all, v_all)。k_all/v_all 是逻辑顺序的 [B, L, Hkv, D]，
    供测试内独立参考对照。
    """
    torch.manual_seed(seed)
    from flashkernels.api import Meta

    cache = make_cache(N, P, Hkv, D, fill=0.0, device=device)
    M = (max_len + P - 1) // P  # ceil(max_len / P)，容纳 max_len 个 token 的页数
    block_tables = torch.zeros(B, M, dtype=torch.int32, device=device)
    if with_padding:
        seq_lens = torch.tensor(
            [max_len, 0, max_len // 2, 0], dtype=torch.int32, device=device
        )[:B]
    else:
        seq_lens = torch.randint(1, max_len + 1, (B,), device=device).to(torch.int32)
    for b in range(B):
        pages = torch.randperm(N, device=device)[:M]
        block_tables[b] = pages
    k_all = torch.randn(B, max_len, Hkv, D, dtype=torch.bfloat16, device=device)
    v_all = torch.randn(B, max_len, Hkv, D, dtype=torch.bfloat16, device=device)
    for b in range(B):
        L = int(seq_lens[b])
        write_sequence(cache, block_tables[b], L, k_all[b], v_all[b])
    q = torch.randn(B, Hq, D, dtype=torch.bfloat16, device=device)
    meta = Meta(
        positions=torch.zeros(B, dtype=torch.int64, device=device),
        block_tables=block_tables,
        seq_lens=seq_lens,
        slots=None,
    )
    return q, meta, cache, k_all, v_all

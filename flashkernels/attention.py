"""K2 · 分页 GQA Decode Attention（Triton，直接路径）。

每次 Decode 的 Query 长度为 1。每个 (batch, q_head) 一个 program 独立执行，
kv_head = q_head // group。按页表定位 KV，沿逻辑位置分块做在线 softmax
（FP32 状态 m / l / a），越过页边界时按 position 重新计算物理页号。

在线 softmax 归约与 Triton Fused Attention 教程一致（文档 3 节 K2）：
    m_new = max(m, max(s))
    alpha = exp(m - m_new)
    p     = exp(s - m_new)
    l     = alpha * l + sum(p)
    a     = alpha * a + p @ V
    m     = m_new
    out   = a / l

循环上界 tl.range(0, L, BLOCK_T) 保证每个 tile 至少含 t0 < L 一个有效位置，
因此不存在整块无效导致的负无穷相减；L == 0 的补齐行直接写零。
"""

from __future__ import annotations

import torch

from .api import Cache, Meta, require_cuda

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _paged_decode_attention_kernel(
        q_ptr,
        out_ptr,
        cache_k_ptr,
        cache_v_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,
        Hq,
        Hkv,
        D: tl.constexpr,
        P: tl.constexpr,
        M: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_b = tl.program_id(1)
        kv_h = pid_h // GROUP

        L = tl.load(seq_lens_ptr + pid_b).to(tl.int32)

        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        q = tl.load(
            q_ptr + pid_b * Hq * D + pid_h * D + d_off, mask=d_mask, other=0.0
        ).to(tl.float32)  # [BLOCK_D]

        m = tl.full([], float("-inf"), tl.float32)
        l = tl.zeros([], tl.float32)
        acc = tl.zeros([BLOCK_D], tl.float32)

        for t0 in tl.range(0, L, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)  # [BLOCK_T] 逻辑位置
            t_mask = t < L
            page_idx = t // P
            off = t % P
            phys = tl.load(
                block_tables_ptr + pid_b * M + page_idx, mask=t_mask, other=0
            ).to(tl.int32)  # [BLOCK_T] 物理页
            slot = phys * P + off  # 物理槽
            base = slot * (Hkv * D) + kv_h * D

            k_tile = tl.load(
                cache_k_ptr + base[:, None] + d_off[None, :],
                mask=t_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_T, BLOCK_D]
            v_tile = tl.load(
                cache_v_ptr + base[:, None] + d_off[None, :],
                mask=t_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            s = tl.sum(q[None, :] * k_tile, axis=1) * scale  # [BLOCK_T]
            s = tl.where(t_mask, s, float("-inf"))

            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new)
            l = alpha * l + tl.sum(p, axis=0)
            acc = alpha * acc + tl.sum(p[:, None] * v_tile, axis=0)
            m = m_new

        denom = tl.where(L > 0, l, 1.0)
        out = acc / denom
        tl.store(
            out_ptr + pid_b * Hq * D + pid_h * D + d_off,
            out.to(tl.bfloat16),
            mask=d_mask,
        )


else:  # pragma: no cover

    def _paged_decode_attention_kernel(*args, **kwargs):
        raise RuntimeError("attention 内核需要 triton；请安装 flashkernels[gpu]")


def decode_attention(
    q: torch.Tensor,
    *,
    meta: Meta,
    cache: Cache,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
    block_t: int = 64,
) -> None:
    """分页 GQA Decode Attention。q: [B, Hq, D]（已旋转），out: [B, Hq, D]。"""
    require_cuda("decode_attention")
    B, Hq, D = q.shape
    Hkv = cache.num_kv_heads
    assert Hq % Hkv == 0, "Hq 必须是 Hkv 的整数倍（GQA）"
    assert D == cache.head_dim
    GROUP = Hq // Hkv
    P = cache.page_size
    M = meta.block_tables.shape[1]
    scale = D ** -0.5
    block_d = 1 << (D - 1).bit_length()  # D 的下一 2 的幂

    bt = meta.block_tables.contiguous()
    sl = meta.seq_lens.contiguous()

    _paged_decode_attention_kernel[(Hq, B)](
        q, out, cache.k, cache.v, bt, sl, scale, Hq, Hkv,
        D=D, P=P, M=M, GROUP=GROUP, BLOCK_D=block_d, BLOCK_T=block_t,
        num_warps=4,
    )


__all__ = ["decode_attention"]

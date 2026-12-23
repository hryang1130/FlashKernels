"""K1 · 预处理融合：逐头 RMSNorm + RoPE + 分页写 KV（Triton）。

与 reference.py 的数值约定一致，但中间量在 FP32 完成，仅最终写回时舍入到 BF16
（文档 3 节明确：Triton 用更高精度中间量时独立标记，不与参考逐位相等）。
Q/K 的权重乘法也在 FP32 完成，与参考的 BF16 权重乘法存在一个舍入级的差异，
由测试门限 rtol=0.02 覆盖；V 不做任何变换，BF16 下按位一致。

每个 program 处理一个头：
- Q 内核：grid (Hq, B)，写 q_out
- KV 内核：grid (Hkv, B)，每个 KV 头仅由一个 program 写，避免 GQA 下两个 Q 头竞争同一槽
"""

from __future__ import annotations

import torch

from .api import Cache, Meta, require_cuda

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - 无 triton 时仅在调用内核时报错
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _q_norm_rope_kernel(
        q_ptr,
        q_out_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        positions_ptr,
        eps,
        Hq,
        D: tl.constexpr,
        HALF: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs = tl.arange(0, HALF)
        base = pid_b * Hq * D + pid_h * D

        x_lo = tl.load(q_ptr + base + offs).to(tl.float32)
        x_hi = tl.load(q_ptr + base + HALF + offs).to(tl.float32)

        var = (tl.sum(x_lo * x_lo) + tl.sum(x_hi * x_hi)) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        x_lo = x_lo * rstd
        x_hi = x_hi * rstd

        w_lo = tl.load(w_ptr + offs).to(tl.float32)
        w_hi = tl.load(w_ptr + HALF + offs).to(tl.float32)
        x_lo = x_lo * w_lo
        x_hi = x_hi * w_hi

        pos = tl.load(positions_ptr + pid_b).to(tl.int32)
        cos_lo = tl.load(cos_ptr + pos * D + offs).to(tl.float32)
        cos_hi = tl.load(cos_ptr + pos * D + HALF + offs).to(tl.float32)
        sin_lo = tl.load(sin_ptr + pos * D + offs).to(tl.float32)
        sin_hi = tl.load(sin_ptr + pos * D + HALF + offs).to(tl.float32)

        # RoPE: rotate_half(x) 的前半是 -x_hi，后半是 x_lo
        out_lo = x_lo * cos_lo - x_hi * sin_lo
        out_hi = x_hi * cos_hi + x_lo * sin_hi

        tl.store(q_out_ptr + base + offs, out_lo.to(tl.bfloat16))
        tl.store(q_out_ptr + base + HALF + offs, out_hi.to(tl.bfloat16))

    @triton.jit
    def _kv_norm_rope_write_kernel(
        k_ptr,
        v_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        positions_ptr,
        slots_ptr,
        cache_k_ptr,
        cache_v_ptr,
        eps,
        Hkv,
        D: tl.constexpr,
        HALF: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs = tl.arange(0, HALF)
        src = pid_b * Hkv * D + pid_h * D

        x_lo = tl.load(k_ptr + src + offs).to(tl.float32)
        x_hi = tl.load(k_ptr + src + HALF + offs).to(tl.float32)

        var = (tl.sum(x_lo * x_lo) + tl.sum(x_hi * x_hi)) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        x_lo = x_lo * rstd
        x_hi = x_hi * rstd

        w_lo = tl.load(w_ptr + offs).to(tl.float32)
        w_hi = tl.load(w_ptr + HALF + offs).to(tl.float32)
        x_lo = x_lo * w_lo
        x_hi = x_hi * w_hi

        pos = tl.load(positions_ptr + pid_b).to(tl.int32)
        cos_lo = tl.load(cos_ptr + pos * D + offs).to(tl.float32)
        cos_hi = tl.load(cos_ptr + pos * D + HALF + offs).to(tl.float32)
        sin_lo = tl.load(sin_ptr + pos * D + offs).to(tl.float32)
        sin_hi = tl.load(sin_ptr + pos * D + HALF + offs).to(tl.float32)

        k_lo = x_lo * cos_lo - x_hi * sin_lo
        k_hi = x_hi * cos_hi + x_lo * sin_hi

        s = tl.load(slots_ptr + pid_b).to(tl.int32)
        valid = s >= 0
        s = tl.where(valid, s, 0)
        dst = s * Hkv * D + pid_h * D

        tl.store(cache_k_ptr + dst + offs, k_lo.to(tl.bfloat16), mask=valid)
        tl.store(cache_k_ptr + dst + HALF + offs, k_hi.to(tl.bfloat16), mask=valid)

        v_lo = tl.load(v_ptr + src + offs)
        v_hi = tl.load(v_ptr + src + HALF + offs)
        tl.store(cache_v_ptr + dst + offs, v_lo.to(tl.bfloat16), mask=valid)
        tl.store(cache_v_ptr + dst + HALF + offs, v_hi.to(tl.bfloat16), mask=valid)


else:  # pragma: no cover

    def _q_norm_rope_kernel(*args, **kwargs):
        raise RuntimeError("fusion 内核需要 triton；请安装 flashkernels[gpu]")

    def _kv_norm_rope_write_kernel(*args, **kwargs):
        raise RuntimeError("fusion 内核需要 triton；请安装 flashkernels[gpu]")


def fused_prepare_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    meta: Meta,
    cache: Cache,
    q_out: torch.Tensor,
) -> None:
    """融合 Q/K RMSNorm + RoPE + 分页写 KV。q/k/v [B, H*, D]，原地写 q_out 与 cache。"""
    require_cuda("fused_prepare_qkv")
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    assert k.shape == (B, Hkv, D) and v.shape == (B, Hkv, D)
    assert D == cache.head_dim and Hkv == cache.num_kv_heads
    assert q_weight.shape == (D,) and k_weight.shape == (D,)
    assert D % 2 == 0, "head_dim 必须为偶数"
    assert meta.slots is not None, "decode 路径需要 meta.slots"
    HALF = D // 2

    positions = meta.positions.contiguous()
    slots = meta.slots.contiguous()

    _q_norm_rope_kernel[(Hq, B)](
        q, q_out, q_weight, cos, sin, positions, eps, Hq,
        D=D, HALF=HALF, num_warps=1,
    )
    _kv_norm_rope_write_kernel[(Hkv, B)](
        k, v, k_weight, cos, sin, positions, slots,
        cache.k, cache.v, eps, Hkv,
        D=D, HALF=HALF, num_warps=1,
    )


__all__ = ["fused_prepare_qkv"]

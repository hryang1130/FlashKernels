"""K5 · FP8 KV Cache 量化（占位：仅纯 Torch 参考的量化/反量化）。

首版固定 fp8_e4m3fn。校准、Prefill 写、Decode 追加与历史读取在后续阶段实现；
这里先提供与文档 5.1 节一致的可测试的量化/反量化原语（CPU 可跑）。
"""

from __future__ import annotations

import torch

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def compute_scale(
    x: torch.Tensor, *, eps_scale: float = 1e-12, amax: torch.Tensor | None = None
) -> torch.Tensor:
    """按通道绝对峰值计算静态 scale：s = max(amax/F, eps_scale)；全零组固定 s=1。"""
    if amax is None:
        amax = x.float().abs().amax(dim=0)  # 沿 token 维，得到 [Hkv, D] 或 [Hkv]
    s = torch.clamp(amax / _FP8_MAX, min=eps_scale)
    s = torch.where(amax == 0, torch.ones_like(s), s)
    return s


def quantize(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """q8 = cast_fp8(clamp(x/s, -F, F))。x: [T, Hkv, D]，scale 广播到 x。"""
    clamped = (x.float() / scale.float()).clamp(-_FP8_MAX, _FP8_MAX)
    return clamped.to(torch.float8_e4m3fn)


def dequantize(q8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x_hat = float(q8) * s。"""
    return q8.float() * scale.float()


__all__ = ["compute_scale", "quantize", "dequantize", "_FP8_MAX"]

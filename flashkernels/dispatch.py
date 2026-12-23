"""K3/K4 · 离线选路与工作区大小。

当前提供最小可用的路径选择：
- CPU / 无 CUDA -> reference（纯 Torch）
- CUDA -> fused（fusion + attention 直接路径）

K3 的 Split-K 选路、K4 的 Graph 桶与工作区尺寸表在后续阶段补充；
此处保留稳定的选择入口，供服务侧适配器调用。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .api import require_cuda


@dataclass(frozen=True)
class DispatchChoice:
    path: str  # "reference" | "direct" | "split_k"
    split_k: int = 1
    workspace_bytes: int = 0


def workspace_bytes(B: int, Hq: int, D: int, splits: int) -> int:
    """Split-K 的 FP32 临时区上界：B*Hq*splits*(D+2)*4 字节（文档 3 节 K3）。"""
    return B * Hq * splits * (D + 2) * 4


def choose_decode_path(
    *,
    B: int,
    Hq: int,
    Hkv: int,
    D: int,
    page_size: int,
    max_seq_len: int,
    use_split_k: bool = False,
) -> DispatchChoice:
    """按形状选择 decode 路径。当前只区分有无 CUDA，Split-K 未实现。"""
    if not torch.cuda.is_available():
        return DispatchChoice("reference")
    if use_split_k:
        splits = max(1, (max_seq_len + 1023) // 1024)
        return DispatchChoice(
            "split_k", splits, workspace_bytes(B, Hq, D, splits)
        )
    return DispatchChoice("direct")


__all__ = ["DispatchChoice", "workspace_bytes", "choose_decode_path"]

"""K3/K4 · 离线选路与工作区大小。

选路依据（CPU 已知序列长度，不读回 GPU 值）：
- 无 CUDA -> reference
- 有 CUDA，短序列 -> direct（每个 (batch, q_head) 一个 program）
- 有 CUDA，长序列 -> split_k（把 KV 区间分给多个 program，两阶段归并）

分片数按 2 的幂增长，长序列默认每 1024 token 一个分片（上限 8）。K4 的
Graph 桶与固定选路配置在后续阶段补充；选路表数据暂不落盘。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .api import Cache, Meta


@dataclass(frozen=True)
class DispatchChoice:
    path: str  # "reference" | "direct" | "split_k"
    split_k: int = 1
    workspace_bytes: int = 0


def workspace_bytes(B: int, Hq: int, D: int, splits: int) -> int:
    """Split-K 的 FP32 临时区上界：B*Hq*splits*(D+2)*4 字节（文档 3 节 K3）。"""
    return B * Hq * splits * (D + 2) * 4


_SPLIT_THRESHOLD = 1024
_MAX_SPLITS = 8


def num_splits(max_seq_len: int) -> int:
    """每 _SPLIT_THRESHOLD 个 token 一个分片，向上取整到 2 的幂，上限 _MAX_SPLITS。

    纯函数，CPU 可测。max_seq_len=0 -> 1。
    """
    if max_seq_len < _SPLIT_THRESHOLD:
        return 1
    chunks = (max_seq_len + _SPLIT_THRESHOLD - 1) // _SPLIT_THRESHOLD
    splits = 1
    while splits < chunks and splits < _MAX_SPLITS:
        splits *= 2
    return splits


def choose_decode_path(
    *,
    B: int,
    Hq: int,
    Hkv: int,
    D: int,
    page_size: int,
    max_seq_len: int,
) -> DispatchChoice:
    """按形状选择 decode 路径。调用方在 CPU 已知序列长度时调用（Graph 捕获前固定）。"""
    if not torch.cuda.is_available():
        return DispatchChoice("reference")
    if max_seq_len >= _SPLIT_THRESHOLD:
        splits = num_splits(max_seq_len)
        return DispatchChoice("split_k", splits, workspace_bytes(B, Hq, D, splits))
    return DispatchChoice("direct")


def decode_attention_auto(
    q: torch.Tensor,
    *,
    meta: Meta,
    cache: Cache,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
) -> DispatchChoice:
    """按序列长度自动选择 direct / split_k / reference 并原地写 out。

    返回本次使用的 DispatchChoice；Graph 场景应改用捕获前固定的 choose_decode_path。
    """
    from .attention import decode_attention as direct
    from .reference import decode_attention as reference

    if not torch.cuda.is_available():
        reference(q, meta=meta, cache=cache, out=out)
        return DispatchChoice("reference")

    B, Hq, D = q.shape
    max_seq_len = int(meta.seq_lens.max())
    choice = choose_decode_path(
        B=B, Hq=Hq, Hkv=cache.num_kv_heads, D=D,
        page_size=cache.page_size, max_seq_len=max_seq_len,
    )
    if choice.path == "split_k":
        from .attention import decode_attention_split_k

        assert workspace is not None, "split_k 需要预分配 workspace"
        decode_attention_split_k(
            q, meta=meta, cache=cache, out=out, workspace=workspace,
            splits=choice.split_k,
        )
    else:
        direct(q, meta=meta, cache=cache, out=out)
    return choice


__all__ = [
    "DispatchChoice",
    "workspace_bytes",
    "num_splits",
    "choose_decode_path",
    "decode_attention_auto",
]

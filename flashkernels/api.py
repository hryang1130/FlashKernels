"""接口版本、元数据、能力检查与共享类型。

对应 docs/02-flashkernels.md 第 2 节的 v1 契约。所有算子原地写入，不返回新分配的
Tensor；调用方保证设备、dtype、头维、stride、页长与工作区满足约束。

本模块不依赖 Triton，可独立导入。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

INTERFACE_VERSION = "v1"
__version__ = "0.1.0"


@dataclass
class Meta:
    """一次 Decode 步骤的只读元数据（所有层共用）。

    positions    [B] int64  从 0 起算的逻辑位置。连续位置首版满足 positions[b] = seq_lens[b]-1。
    block_tables [B, M] int32  逻辑页到物理页的映射；补齐行右侧可填充任意值（被 seq_lens 屏蔽）。
    seq_lens     [B] int32  含刚写入 token 的有效长度；有效行 >= 1，补齐行为 0。
    slots        [B] int64  本步要写的物理槽；补齐行为 -1。
    """

    positions: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    slots: torch.Tensor | None = None


@dataclass
class Cache:
    """单层 KV 视图。引擎在层维取视图，K 与 V 各一份。

    k / v 形状 [num_pages, page_size, num_kv_heads, head_dim]。
    BF16 模式下 k_scale / v_scale 为 None；FP8 首版各为 [Hkv] FP32。
    """

    k: torch.Tensor
    v: torch.Tensor
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None

    @property
    def num_pages(self) -> int:
        return self.k.shape[0]

    @property
    def page_size(self) -> int:
        return self.k.shape[1]

    @property
    def num_kv_heads(self) -> int:
        return self.k.shape[2]

    @property
    def head_dim(self) -> int:
        return self.k.shape[3]


def capabilities() -> dict[str, Any]:
    """返回当前环境的运行能力（不抛异常，供启动阶段记录与回退判断）。"""
    info: dict[str, Any] = {
        "interface_version": INTERFACE_VERSION,
        "package_version": __version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_capability"] = torch.cuda.get_device_capability(0)
        info["cuda_runtime"] = torch.version.cuda
    triton_version = _triton_version()
    info["triton"] = triton_version
    return info


def require_cuda(what: str = "flashkernels") -> None:
    """需要 CUDA 的内核入口；无 GPU 时给出明确错误而非静默回退。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{what} 需要 CUDA，但当前环境 torch.cuda.is_available()=False"
        )


def _triton_version() -> str | None:
    try:
        import triton  # type: ignore

        return getattr(triton, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return None


__all__ = [
    "INTERFACE_VERSION",
    "__version__",
    "Meta",
    "Cache",
    "capabilities",
    "require_cuda",
]

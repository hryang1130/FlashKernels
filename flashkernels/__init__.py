"""FlashKernels：Qwen3 分页 Decode 与 KV 量化的 GPU 算子包。

接口见 docs/02-flashkernels.md 的 v1 契约。本包不导入 LlmGo 的 engine，
可独立生成输入、独立安装与测试。

K0（纯 Torch 参考）在无 GPU 环境即可运行；K1/K2 的 Triton 内核需要 CUDA。
"""

from .api import INTERFACE_VERSION, __version__, Cache, Meta, capabilities

__all__ = [
    "INTERFACE_VERSION",
    "__version__",
    "Cache",
    "Meta",
    "capabilities",
]

"""计时工具：CPU 墙钟 + CUDA event 计时。

CUDA 计时遵守 docs/02-flashkernels.md 7.2 节约定：测量前完成编译/调优/预热，
在调用方当前 stream 上用 events 分组计时，计时区间外等待结束。计时期间不触发
device sync（除明确的测量边界）。
"""

from __future__ import annotations

import time

import torch


class Timer:
    """CPU 墙钟计时上下文。用于纯 Python 参考路径（K0）。"""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.elapsed_s: float = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_s = time.perf_counter() - self._t0


def cuda_timed(fn, *args, warmup: int = 20, iters: int = 100, **kwargs) -> float:
    """在调用方当前 stream 上对 fn(*args, **kwargs) 计时，返回每次调用的中位数秒数。

    fn 应是一个无返回值的 kernel 调用（或返回可丢弃结果）。计时用 CUDA events，
    不插入 device sync。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_timed 需要 CUDA")
    # 预热：触发 JIT 编译与 autotune。
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        start.record()
        fn(*args, **kwargs)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / 1e3)
    samples.sort()
    return samples[len(samples) // 2]


__all__ = ["Timer", "cuda_timed"]

"""K3 选路的纯逻辑单测（CPU 可跑，不依赖 CUDA）。"""

from __future__ import annotations

from flashkernels.dispatch import num_splits, workspace_bytes


def test_num_splits() -> None:
    # 短于阈值 -> 1
    assert num_splits(0) == 1
    assert num_splits(1) == 1
    assert num_splits(1023) == 1
    # 阈值附近
    assert num_splits(1024) == 1
    assert num_splits(1025) == 2
    assert num_splits(2048) == 2
    assert num_splits(2049) == 4
    # 向上取整到 2 的幂
    assert num_splits(3000) == 4
    assert num_splits(4096) == 4
    assert num_splits(4097) == 8
    # 上限 8
    assert num_splits(100000) == 8


def test_workspace_bytes() -> None:
    # B*Hq*splits*(D+2)*4
    assert workspace_bytes(2, 4, 128, 2) == 2 * 4 * 2 * 130 * 4
    assert workspace_bytes(1, 16, 128, 1) == 1 * 16 * 1 * 130 * 4

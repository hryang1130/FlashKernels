# FlashKernels

Qwen3 分页 Decode 与 KV 量化的 GPU 算子包。设计文档见 `02-flashkernels.md`。

接收 Q/K/V 投影与页表，在 GPU 上完成逐头 RMSNorm、RoPE、KV 分页写入与分页 GQA
Decode Attention。本包不导入 LlmGo 的 `engine`，可独立生成输入、独立安装与测试。

## 安装与测试

```bash
pip install -e ".[test]"      # 纯 Torch 参考（K0）与数值测试
pip install -e ".[bench]"     # 另加 triton（GPU 内核 K1/K2）
python -m pytest -q
```

无 GPU 时，Triton 内核测试自动跳过（`需要 CUDA`）。

## 模块

- `api.py` — 接口版本 v1、能力检查、`Meta` / `Cache` 共享类型
- `reference.py` — 独立 Torch 参考（K0，CPU 可跑）
- `fusion.py` — K1：逐头 RMSNorm + RoPE + 分页写 KV（Triton）
- `attention.py` — K2：分页 GQA Decode Attention（Triton，直接路径）
- `dispatch.py` — K3/K4：离线选路与工作区大小（当前仅区分 CPU/GPU）
- `quantization.py` — K5：FP8 KV 量化/反量化原语（纯 Torch）

## 数值约定

与 LlmGo/engine/layers.py 一致：RMSNorm 用 FP32 平方均值、RoPE 为 rotate_half
风格；Attention 在线 softmax 保持 FP32 状态。Triton 内核中间量在 FP32 完成，
与参考的 BF16 舍入存在一个舍入级差异，由测试门限 `rtol=0.02` 覆盖；V 不做变换，
BF16 下按位一致。

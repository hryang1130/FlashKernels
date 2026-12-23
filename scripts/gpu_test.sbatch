#!/bin/bash
#SBATCH -J flashkernels-gpu
#SBATCH -p q-4090
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -o logs/gpu-test-%j.log
set -x

echo "node: $(hostname)  time: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi -L

cd "$HOME/FlashKernels"

# 复用 LlmGo 的 venv（torch 2.8.0+cu128 / triton 3.4.0 / pytest）
if [ -f "$HOME/LlmGo/.venv/bin/activate" ]; then
  source "$HOME/LlmGo/.venv/bin/activate"
else
  echo "missing LlmGo venv" >&2; exit 1
fi

python - <<'PY'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("triton", triton.__version__)
PY

# 可选：editable 安装（uv venv 无 pip，用 uv）。即便跳过安装，
# 从 FlashKernels/ 目录 `python -m pytest` 也会把 cwd 加入 sys.path 而正常导入。
export PATH="$HOME/.local/bin:$PATH"
uv pip install -e ".[test]" --no-deps -q 2>/dev/null || echo "editable install skipped"

echo "=== pytest ==="
python -m pytest -q

echo "=== done: $(date) ==="

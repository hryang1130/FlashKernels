"""独立 Torch 参考实现（K0）。

不导入 LlmGo 的 engine，直接按逻辑序列计算。用途：
1. 与融合 Triton 内核（fusion.py / attention.py）对照数值；
2. 固化分页寻址与哨兵检查的回归测试；
3. 无 GPU 环境下作为唯一可运行的路径。

数值约定与 LlmGo/engine/layers.py 完全一致：
- RMSNorm：FP32 求平方均值 -> rsqrt(mean(x^2)+eps) -> 转回输入 dtype -> 乘权重
- RoPE：rotate_half 风格，cos/sin 表 [max_position, head_dim]，两个半区频率相同
- Attention：scores 用输入 dtype 矩阵乘后转 FP32 再乘 scale，softmax 后转回 dtype
"""

from __future__ import annotations

import torch

from .api import Cache, Meta


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """沿最后一维对每个头单独做 RMSNorm（weight 与 x 同 dtype）。"""
    dtype = x.dtype
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return weight.to(dtype) * x32.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    x: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """x: [..., H, D]，positions: [...] 逻辑位置，cos/sin: [max_position, D]。

    位置表索引后得到 [..., D]，在头维（倒数第二维）前插入单例以广播到 x。
    """
    c = cos[positions].unsqueeze(-2).to(x.dtype)
    s = sin[positions].unsqueeze(-2).to(x.dtype)
    return x * c + rotate_half(x) * s


def make_rope_tables(
    head_dim: int,
    max_position: int,
    theta: float = 1_000_000.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构建与 LlmGo RotaryEmbedding 相同的 cos/sin 表 [max_position, head_dim]。"""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    t = torch.arange(max_position, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [max_position, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # 两个半区频率重复
    return emb.cos().to(dtype), emb.sin().to(dtype)


def store_prefill(
    k_rot: torch.Tensor, v: torch.Tensor, *, slots: torch.Tensor, cache: Cache
) -> None:
    """把已旋转的 K 和原始 V 写入物理槽。k_rot/v: [T, Hkv, D]，slots: [T]。

    原地写入 cache.k/cache.v；slot == -1 的行跳过。
    """
    valid = slots >= 0
    if not bool(valid.any()):
        return
    s = slots[valid].long()
    page = s // cache.page_size
    off = s % cache.page_size
    cache.k[page, off] = k_rot[valid].to(cache.k.dtype)
    cache.v[page, off] = v[valid].to(cache.v.dtype)


def prepare_qkv(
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
    """Q/K 归一化 + RoPE + 写 KV。q/k/v 均为 [B, H*, D]，meta.positions/slots 为 [B]。

    原地写 q_out（旋转后的 Q）与本步 K/V（写入 meta.slots 指向的物理槽）。
    """
    qn = rms_norm(q, q_weight, eps)
    kn = rms_norm(k, k_weight, eps)
    q_rot = apply_rope(qn, meta.positions, cos, sin)
    k_rot = apply_rope(kn, meta.positions, cos, sin)
    q_out.copy_(q_rot)
    if meta.slots is not None:
        store_prefill(k_rot, v, slots=meta.slots, cache=cache)


def decode_attention(
    q: torch.Tensor,
    *,
    meta: Meta,
    cache: Cache,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
) -> None:
    """分页 GQA Decode Attention。q: [B, Hq, D]（已旋转），out: [B, Hq, D]。

    对每条序列按页表读取有效历史，计算 softmax attention。补齐行（seq_len=0）写零。
    """
    B, Hq, D = q.shape
    Hkv = cache.num_kv_heads
    group = Hq // Hkv
    scale = D ** -0.5
    for b in range(B):
        L = int(meta.seq_lens[b])
        if L <= 0:
            out[b].zero_()
            continue
        npages = (L + cache.page_size - 1) // cache.page_size
        pages = meta.block_tables[b, :npages].long()
        k = cache.k[pages].reshape(-1, Hkv, D)[:L]  # [L, Hkv, D]
        v = cache.v[pages].reshape(-1, Hkv, D)[:L]
        if group != 1:
            k = k.repeat_interleave(group, dim=1)  # [L, Hq, D]
            v = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[b], k).float() * scale  # [Hq, L]
        weights = torch.softmax(scores, dim=-1).to(q.dtype)
        out[b] = torch.einsum("hl,lhd->hd", weights, v)


__all__ = [
    "rms_norm",
    "rotate_half",
    "apply_rope",
    "make_rope_tables",
    "store_prefill",
    "prepare_qkv",
    "decode_attention",
]

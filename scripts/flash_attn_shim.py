"""Pure-PyTorch compatibility shim for flash_attn & outlines used by NeuroVFM.

Allows loading and running mlinslab/neurovfm-llm on PyTorch 2.14+cu130 (e.g., GB10)
without compiling custom flash_attn CUDA extensions, while preserving exact state_dict
keys and numerical semantics (FP32 residual accumulation + tanh-approximate GELU +
variable-length scaled dot-product attention).
"""

from __future__ import annotations

import sys
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusedDense(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        return_residual: bool = False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.return_residual = return_residual

    def forward(self, x: torch.Tensor):
        out = F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return (out, x) if self.return_residual else out


class FusedMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        bias1: bool = True,
        bias2: bool = True,
        activation: str = "gelu_approx",
        return_residual: bool = False,
        checkpoint_lvl: int = 0,
        heuristic: str = "auto",
        device=None,
        dtype=None,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.activation = activation
        self.return_residual = return_residual
        self.checkpoint_lvl = checkpoint_lvl
        self.heuristic = heuristic
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias1, device=device, dtype=dtype)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias2, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, process_group=None):
        dtype = x.dtype
        y = F.linear(x, self.fc1.weight.to(dtype), self.fc1.bias.to(dtype) if self.fc1.bias is not None else None)
        if self.activation == "gelu_approx":
            y = F.gelu(y, approximate="tanh")
        elif self.activation == "relu":
            y = F.relu(y)
        elif self.activation == "sqrelu":
            y = F.relu(y) ** 2
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
        y = F.linear(y, self.fc2.weight.to(dtype), self.fc2.bias.to(dtype) if self.fc2.bias is not None else None)
        return (y, x) if self.return_residual else y


class RMSNorm(nn.Module):
    """Sentinel class so isinstance(norm, RMSNorm) evaluates False for nn.LayerNorm."""

    pass


def layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    rowscale: Optional[torch.Tensor] = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    is_rms_norm: bool = False,
    **kwargs,
):
    if is_rms_norm:
        raise NotImplementedError("RMSNorm not implemented in shim")
    if dropout_p > 0.0:
        x = F.dropout(x, p=dropout_p, training=True)
    if rowscale is not None:
        x = x * rowscale.unsqueeze(-1)
    if residual is not None:
        if residual_in_fp32:
            res = x.float() + residual.float()
        else:
            res = x + residual.to(x.dtype)
    else:
        res = x.float() if residual_in_fp32 else x

    y = F.layer_norm(
        res.float(),
        (weight.shape[0],),
        weight.float(),
        bias.float() if bias is not None else None,
        eps,
    ).to(x.dtype)

    if prenorm:
        return y, res
    return y


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    # qkv: (total_tokens, 3, num_heads, head_dim)
    outs = []
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        if e <= s:
            continue
        seg = qkv[s:e]  # (L, 3, H, D)
        q, k, v = seg.unbind(dim=1)  # each (L, H, D)
        q = q.transpose(0, 1).unsqueeze(0)  # (1, H, L, D)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
        )
        outs.append(o.squeeze(0).transpose(0, 1))  # (L, H, D)
    return torch.cat(outs, dim=0)


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    # q: (total_q, H, D), kv: (total_k, 2, H, D)
    outs = []
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    for i in range(len(cu_q) - 1):
        sq, eq = cu_q[i], cu_q[i + 1]
        sk, ek = cu_k[i], cu_k[i + 1]
        if eq <= sq:
            continue
        qi = q[sq:eq].transpose(0, 1).unsqueeze(0)
        ki, vi = kv[sk:ek].unbind(dim=1)
        ki = ki.transpose(0, 1).unsqueeze(0)
        vi = vi.transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(
            qi, ki, vi, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
        )
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0)


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    # qkv: (B, L, 3, H, D)
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    o = F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
    )
    return o.transpose(1, 2)


class _DummyPatchEmbed(nn.Module):
    pass


class _DummyJSONLogitsProcessor:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "outlines JSONLogitsProcessor is stubbed; omit generation_schema to use native JSON generation."
        )


def install_shims() -> None:
    """Install flash_attn and outlines shims into sys.modules if not already installed."""
    if "flash_attn" not in sys.modules:
        fa = types.ModuleType("flash_attn")
        fa.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
        fa.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
        fa.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func

        fa_layers = types.ModuleType("flash_attn.layers")
        fa_patch = types.ModuleType("flash_attn.layers.patch_embed")
        fa_patch.PatchEmbed = _DummyPatchEmbed

        fa_ops = types.ModuleType("flash_attn.ops")
        fa_triton = types.ModuleType("flash_attn.ops.triton")
        fa_ln = types.ModuleType("flash_attn.ops.triton.layer_norm")
        fa_ln.layer_norm_fn = layer_norm_fn
        fa_ln.RMSNorm = RMSNorm

        fa_fd = types.ModuleType("flash_attn.ops.fused_dense")
        fa_fd.FusedDense = FusedDense
        fa_fd.ColumnParallelLinear = None
        fa_fd.RowParallelLinear = None

        fa_modules = types.ModuleType("flash_attn.modules")
        fa_mlp = types.ModuleType("flash_attn.modules.mlp")
        fa_mlp.FusedMLP = FusedMLP

        fa.layers = fa_layers
        fa_layers.patch_embed = fa_patch
        fa.ops = fa_ops
        fa_ops.triton = fa_triton
        fa_triton.layer_norm = fa_ln
        fa_ops.fused_dense = fa_fd
        fa.modules = fa_modules
        fa_modules.mlp = fa_mlp

        for name, mod in [
            ("flash_attn", fa),
            ("flash_attn.layers", fa_layers),
            ("flash_attn.layers.patch_embed", fa_patch),
            ("flash_attn.ops", fa_ops),
            ("flash_attn.ops.triton", fa_triton),
            ("flash_attn.ops.triton.layer_norm", fa_ln),
            ("flash_attn.ops.fused_dense", fa_fd),
            ("flash_attn.modules", fa_modules),
            ("flash_attn.modules.mlp", fa_mlp),
        ]:
            sys.modules[name] = mod

    if "outlines" not in sys.modules:
        try:
            import outlines  # noqa: F401
        except ImportError:
            ol = types.ModuleType("outlines")
            ol_cache = types.ModuleType("outlines.caching")
            ol_cache.disable_cache = lambda: None
            ol_proc = types.ModuleType("outlines.processors")
            ol_struct = types.ModuleType("outlines.processors.structured")
            ol_struct.JSONLogitsProcessor = _DummyJSONLogitsProcessor

            ol.caching = ol_cache
            ol.processors = ol_proc
            ol_proc.structured = ol_struct
            for name, mod in [
                ("outlines", ol),
                ("outlines.caching", ol_cache),
                ("outlines.processors", ol_proc),
                ("outlines.processors.structured", ol_struct),
            ]:
                sys.modules[name] = mod

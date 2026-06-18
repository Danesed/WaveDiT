"""Largely Extended to 3D from https://github.com/crowsonkb/k-diffusion"""

from dataclasses import dataclass
from functools import lru_cache, reduce
import math
from typing import Union

from einops import rearrange
import torch
from torch import nn
import torch._dynamo
from torch.nn import functional as F

from . import flags, flops
from . import layers
from .axial_rope import make_axial_pos


from .neighborhood_attention import na2d as neighborhood_attention_2d

try:
    import flash_attn
except ImportError:
    flash_attn = None


if flags.get_use_compile():
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    torch._dynamo.config.suppress_errors = True


# Helpers

def zero_init(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def checkpoint(function, *args, **kwargs):
    if flags.get_checkpointing():
        kwargs.setdefault("use_reentrant", True)
        return torch.utils.checkpoint.checkpoint(function, *args, **kwargs)
    else:
        return function(*args, **kwargs)


def downscale_pos(pos):
    pos = rearrange(pos, "... (h nh) (w nw) e -> ... h w (nh nw) e", nh=2, nw=2)
    return torch.mean(pos, dim=-2)


# Param tags

def tag_param(param, tag):
    if not hasattr(param, "_tags"):
        param._tags = set([tag])
    else:
        param._tags.add(tag)
    return param


def tag_module(module, tag):
    for param in module.parameters():
        tag_param(param, tag)
    return module


def apply_wd(module):
    for name, param in module.named_parameters():
        if name.endswith("weight"):
            tag_param(param, "wd")
    return module


def filter_params(function, module):
    for param in module.parameters():
        tags = getattr(param, "_tags", set())
        if function(tags):
            yield param


# Kernels

@flags.compile_wrap
def linear_geglu(x, weight, bias=None):
    x = x @ weight.mT
    if bias is not None:
        x = x + bias
    x, gate = x.chunk(2, dim=-1)
    return x * F.gelu(gate)


@flags.compile_wrap
def rms_norm(x, scale, eps):
    dtype = reduce(torch.promote_types, (x.dtype, scale.dtype, torch.float32))
    mean_sq = torch.mean(x.to(dtype)**2, dim=-1, keepdim=True)
    scale = scale.to(dtype) * torch.rsqrt(mean_sq + eps)
    return x * scale.to(x.dtype)


@flags.compile_wrap
def scale_for_cosine_sim(q, k, scale, eps):
    dtype = reduce(torch.promote_types, (q.dtype, k.dtype, scale.dtype, torch.float32))
    sum_sq_q = torch.sum(q.to(dtype)**2, dim=-1, keepdim=True)
    sum_sq_k = torch.sum(k.to(dtype)**2, dim=-1, keepdim=True)
    sqrt_scale = torch.sqrt(scale.to(dtype))
    scale_q = sqrt_scale * torch.rsqrt(sum_sq_q + eps)
    scale_k = sqrt_scale * torch.rsqrt(sum_sq_k + eps)
    return q * scale_q.to(q.dtype), k * scale_k.to(k.dtype)


@flags.compile_wrap
def scale_for_cosine_sim_qkv(qkv, scale, eps):
    q, k, v = qkv.unbind(2)
    q, k = scale_for_cosine_sim(q, k, scale[:, None], eps)
    return torch.stack((q, k, v), dim=2)


# Layers

class Linear(nn.Linear):
    def forward(self, x):
        flops.op(flops.op_linear, x.shape, self.weight.shape)
        return super().forward(x)


class LinearGEGLU(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features * 2, bias=bias)
        self.out_features = out_features

    def forward(self, x):
        flops.op(flops.op_linear, x.shape, self.weight.shape)
        return linear_geglu(x, self.weight, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, shape, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(shape))

    def extra_repr(self):
        return f"shape={tuple(self.scale.shape)}, eps={self.eps}"

    def forward(self, x):
        return rms_norm(x, self.scale, self.eps)


class AdaRMSNorm(nn.Module):
    def __init__(self, features, cond_features, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.linear = apply_wd(zero_init(Linear(cond_features, features, bias=False)))
        tag_module(self.linear, "mapping")

    def extra_repr(self):
        return f"eps={self.eps},"

    def forward(self, x, cond):
        # Calculate the scale from the conditioning signal
        scale = self.linear(cond) + 1

        # Adapt the scale's shape to the input tensor's dimensionality for correct broadcasting
        if x.ndim == 4:  # For 4D image-like tensors: (Batch, Height, Width, Channels)
            scale = scale[:, None, None, :]
        elif x.ndim == 3:  # For 3D token sequences: (Batch, NumTokens, Channels)
            scale = scale[:, None, :]
        elif x.ndim == 2:  # For 2D features: (Batch, Channels)
            pass  # No unsqueezing needed as scale shape (Batch, Channels) already matches
        else:
            # Raise an error for unsupported tensor shapes to prevent silent failures.
            raise ValueError(f"AdaRMSNorm received an input tensor `x` with an unsupported number of dimensions: {x.ndim}")

        return rms_norm(x, scale, self.eps)

# Rotary position embeddings

@flags.compile_wrap
def apply_rotary_emb(x, theta, conj=False):
    out_dtype = x.dtype
    dtype = reduce(torch.promote_types, (x.dtype, theta.dtype, torch.float32))
    d = theta.shape[-1]
    assert d * 2 <= x.shape[-1]
    x1, x2, x3 = x[..., :d], x[..., d : d * 2], x[..., d * 2 :]
    x1, x2, theta = x1.to(dtype), x2.to(dtype), theta.to(dtype)
    cos, sin = torch.cos(theta), torch.sin(theta)
    sin = -sin if conj else sin
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    y1, y2 = y1.to(out_dtype), y2.to(out_dtype)
    return torch.cat((y1, y2, x3), dim=-1)


@flags.compile_wrap
def _apply_rotary_emb_inplace(x, theta, conj):
    dtype = reduce(torch.promote_types, (x.dtype, theta.dtype, torch.float32))
    d = theta.shape[-1]
    assert d * 2 <= x.shape[-1]
    x1, x2 = x[..., :d], x[..., d : d * 2]
    x1_, x2_, theta = x1.to(dtype), x2.to(dtype), theta.to(dtype)
    cos, sin = torch.cos(theta), torch.sin(theta)
    sin = -sin if conj else sin
    y1 = x1_ * cos - x2_ * sin
    y2 = x2_ * cos + x1_ * sin
    x1.copy_(y1)
    x2.copy_(y2)


class ApplyRotaryEmbeddingInplace(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, theta, conj = inputs
        ctx.mark_dirty(x)
        ctx.save_for_backward(theta)
        ctx.save_for_forward(theta)
        ctx.conj = conj

    @staticmethod
    def forward(x, theta, conj):
        _apply_rotary_emb_inplace(x, theta, conj)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        theta, = ctx.saved_tensors
        grad_output = ApplyRotaryEmbeddingInplace.apply(grad_output.clone(), theta, not ctx.conj)
        return grad_output, None, None

    @staticmethod
    def jvp(ctx, grad_input, _, __):
        theta, = ctx.saved_tensors
        return ApplyRotaryEmbeddingInplace.apply(grad_input, theta, ctx.conj)


def apply_rotary_emb_(x, theta):
    return ApplyRotaryEmbeddingInplace.apply(x, theta, False)


class AxialRoPE(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        log_min = math.log(math.pi)
        log_max = math.log(10.0 * math.pi)
        freqs = torch.linspace(log_min, log_max, n_heads * dim // 4 + 1)[:-1].exp()
        self.register_buffer("freqs", freqs.view(dim // 4, n_heads).T.contiguous())

    def extra_repr(self):
        return f"dim={self.freqs.shape[1] * 4}, n_heads={self.freqs.shape[0]}"

    def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs.to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs.to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1)


# Shifted window attention

def window(window_size, x):
    *b, h, w, c = x.shape
    x = torch.reshape(
        x,
        (*b, h // window_size, window_size, w // window_size, window_size, c),
    )
    x = torch.permute(
        x,
        (*range(len(b)), -5, -3, -4, -2, -1),
    )
    return x


def unwindow(x):
    *b, h, w, wh, ww, c = x.shape
    x = torch.permute(x, (*range(len(b)), -5, -3, -4, -2, -1))
    x = torch.reshape(x, (*b, h * wh, w * ww, c))
    return x


def shifted_window(window_size, window_shift, x):
    x = torch.roll(x, shifts=(window_shift, window_shift), dims=(-2, -3))
    windows = window(window_size, x)
    return windows


def shifted_unwindow(window_shift, x):
    x = unwindow(x)
    x = torch.roll(x, shifts=(-window_shift, -window_shift), dims=(-2, -3))
    return x


@lru_cache
def make_shifted_window_masks(n_h_w, n_w_w, w_h, w_w, shift, device=None):
    ph_coords = torch.arange(n_h_w, device=device)
    pw_coords = torch.arange(n_w_w, device=device)
    h_coords = torch.arange(w_h, device=device)
    w_coords = torch.arange(w_w, device=device)
    patch_h, patch_w, q_h, q_w, k_h, k_w = torch.meshgrid(
        ph_coords,
        pw_coords,
        h_coords,
        w_coords,
        h_coords,
        w_coords,
        indexing="ij",
    )
    is_top_patch = patch_h == 0
    is_left_patch = patch_w == 0
    q_above_shift = q_h < shift
    k_above_shift = k_h < shift
    q_left_of_shift = q_w < shift
    k_left_of_shift = k_w < shift
    m_corner = (
        is_left_patch
        & is_top_patch
        & (q_left_of_shift == k_left_of_shift)
        & (q_above_shift == k_above_shift)
    )
    m_left = is_left_patch & ~is_top_patch & (q_left_of_shift == k_left_of_shift)
    m_top = ~is_left_patch & is_top_patch & (q_above_shift == k_above_shift)
    m_rest = ~is_left_patch & ~is_top_patch
    m = m_corner | m_left | m_top | m_rest
    return m


def apply_window_attention(window_size, window_shift, q, k, v, scale=None):
    # prep windows and masks
    q_windows = shifted_window(window_size, window_shift, q)
    k_windows = shifted_window(window_size, window_shift, k)
    v_windows = shifted_window(window_size, window_shift, v)
    b, heads, h, w, wh, ww, d_head = q_windows.shape
    mask = make_shifted_window_masks(h, w, wh, ww, window_shift, device=q.device)
    q_seqs = torch.reshape(q_windows, (b, heads, h, w, wh * ww, d_head))
    k_seqs = torch.reshape(k_windows, (b, heads, h, w, wh * ww, d_head))
    v_seqs = torch.reshape(v_windows, (b, heads, h, w, wh * ww, d_head))
    mask = torch.reshape(mask, (h, w, wh * ww, wh * ww))

    # do the attention here
    flops.op(flops.op_attention, q_seqs.shape, k_seqs.shape, v_seqs.shape)
    qkv = F.scaled_dot_product_attention(q_seqs, k_seqs, v_seqs, mask, scale=scale)

    # unwindow
    qkv = torch.reshape(qkv, (b, heads, h, w, wh, ww, d_head))
    return shifted_unwindow(window_shift, qkv)


# Transformer layers


def use_flash_2(x):
    if not flags.get_use_flash_attention_2():
        return False
    if flash_attn is None:
        return False
    if x.device.type != "cuda":
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    return True


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, d_head, cond_features, dropout=0.0):
        super().__init__()
        self.d_head = d_head
        self.n_heads = d_model // d_head
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj = apply_wd(Linear(d_model, d_model * 3, bias=False))
        self.scale = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.pos_emb = AxialRoPE(d_head // 2, self.n_heads)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = apply_wd(zero_init(Linear(d_model, d_model, bias=False)))

    def extra_repr(self):
        return f"d_head={self.d_head},"

    def forward(self, x, pos, cond):
        skip = x
        x = self.norm(x, cond)
        qkv = self.qkv_proj(x)
        pos = rearrange(pos, "... h w e -> ... (h w) e").to(qkv.dtype)
        theta = self.pos_emb(pos)
        if use_flash_2(qkv):
            qkv = rearrange(qkv, "n h w (t nh e) -> n (h w) t nh e", t=3, e=self.d_head)
            qkv = scale_for_cosine_sim_qkv(qkv, self.scale, 1e-6)
            theta = torch.stack((theta, theta, torch.zeros_like(theta)), dim=-3)
            qkv = apply_rotary_emb_(qkv, theta)
            flops_shape = qkv.shape[-5], qkv.shape[-2], qkv.shape[-4], qkv.shape[-1]
            flops.op(flops.op_attention, flops_shape, flops_shape, flops_shape)
            x = flash_attn.flash_attn_qkvpacked_func(qkv, softmax_scale=1.0)
            x = rearrange(x, "n (h w) nh e -> n h w (nh e)", h=skip.shape[-3], w=skip.shape[-2])
        else:
            q, k, v = rearrange(qkv, "n h w (t nh e) -> t n nh (h w) e", t=3, e=self.d_head)
            q, k = scale_for_cosine_sim(q, k, self.scale[:, None, None], 1e-6)
            theta = theta.movedim(-2, -3)
            q = apply_rotary_emb_(q, theta)
            k = apply_rotary_emb_(k, theta)
            flops.op(flops.op_attention, q.shape, k.shape, v.shape)
            x = F.scaled_dot_product_attention(q, k, v, scale=1.0)
            x = rearrange(x, "n nh (h w) e -> n h w (nh e)", h=skip.shape[-3], w=skip.shape[-2])
        x = self.dropout(x)
        x = self.out_proj(x)
        return x + skip


class NeighborhoodSelfAttentionBlock(nn.Module):
    def __init__(self, d_model, d_head, cond_features, kernel_size, dropout=0.0):
        super().__init__()
        self.d_head = d_head
        self.n_heads = d_model // d_head
        self.kernel_size = kernel_size
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj = apply_wd(Linear(d_model, d_model * 3, bias=False))
        self.scale = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.pos_emb = AxialRoPE(d_head // 2, self.n_heads)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = apply_wd(zero_init(Linear(d_model, d_model, bias=False)))

    def extra_repr(self):
        return f"d_head={self.d_head}, kernel_size={self.kernel_size}"

    def forward(self, x, pos, cond):
        skip = x
        x = self.norm(x, cond)
        qkv = self.qkv_proj(x)
        q, k, v = rearrange(qkv, "n h w (t nh e) -> t n h w nh e", t=3, e=self.d_head)
        q, k = scale_for_cosine_sim(q, k, self.scale[:, None], 1e-6)
        theta = self.pos_emb(pos)
        q = apply_rotary_emb_(q, theta)
        k = apply_rotary_emb_(k, theta)
        flops.op(flops.op_natten, q.shape, k.shape, v.shape, self.kernel_size)
        x = neighborhood_attention_2d(q, k, v, self.kernel_size, scale=1.0)
        x = rearrange(x, "n h w nh e -> n h w (nh e)")
        x = self.dropout(x)
        x = self.out_proj(x)
        return x + skip


class ShiftedWindowSelfAttentionBlock(nn.Module):
    def __init__(self, d_model, d_head, cond_features, window_size, window_shift, dropout=0.0):
        super().__init__()
        self.d_head = d_head
        self.n_heads = d_model // d_head
        self.window_size = window_size
        self.window_shift = window_shift
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj = apply_wd(Linear(d_model, d_model * 3, bias=False))
        self.scale = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.pos_emb = AxialRoPE(d_head // 2, self.n_heads)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = apply_wd(zero_init(Linear(d_model, d_model, bias=False)))

    def extra_repr(self):
        return f"d_head={self.d_head}, window_size={self.window_size}, window_shift={self.window_shift}"

    def forward(self, x, pos, cond):
        skip = x
        x = self.norm(x, cond)
        qkv = self.qkv_proj(x)
        q, k, v = rearrange(qkv, "n h w (t nh e) -> t n nh h w e", t=3, e=self.d_head)
        q, k = scale_for_cosine_sim(q, k, self.scale[:, None, None, None], 1e-6)
        theta = self.pos_emb(pos).movedim(-2, -4)
        q = apply_rotary_emb_(q, theta)
        k = apply_rotary_emb_(k, theta)
        x = apply_window_attention(self.window_size, self.window_shift, q, k, v, scale=1.0)
        x = rearrange(x, "n nh h w e -> n h w (nh e)")
        x = self.dropout(x)
        x = self.out_proj(x)
        return x + skip


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model, d_ff, cond_features, dropout=0.0):
        super().__init__()
        self.norm = AdaRMSNorm(d_model, cond_features)
        self.up_proj = apply_wd(LinearGEGLU(d_model, d_ff, bias=False))
        self.dropout = nn.Dropout(dropout)
        self.down_proj = apply_wd(zero_init(Linear(d_ff, d_model, bias=False)))
        self.gate = nn.Parameter(torch.zeros(1))


    def forward(self, x, cond):
        skip = x
        x = self.norm(x, cond)
        x = self.up_proj(x)
        x = self.dropout(x)
        x = self.down_proj(x)
        return skip + x * torch.sigmoid(self.gate)


class SpatioTemporalAttentionBlock(nn.Module):
    """
    An efficient attention block that factorizes attention spatio-temporally.
    1. Spatial Attention: Attends within each 2D slice.
    2. Temporal (Depth) Attention: Attends across the depth dimension at each spatial token location.
    This is inspired by video transformer architectures.
    """
    def __init__(self, d_model, d_head, cond_features, dropout=0.0):
        super().__init__()
        self.d_head = d_head
        self.n_heads = d_model // d_head

        # --- Layers for Spatial Attention (within each slice) ---
        self.norm_spatial = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj_spatial = apply_wd(Linear(d_model, d_model * 3, bias=False))
        self.scale_spatial = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.pos_emb = AxialRoPE(d_head // 2, self.n_heads) # 2D RoPE for spatial
        self.out_proj_spatial = apply_wd(zero_init(Linear(d_model, d_model, bias=False)))
        
        # --- Layers for Temporal (Depth-wise) Attention ---
        self.norm_depth = AdaRMSNorm(d_model, cond_features)
        self.qkv_proj_depth = apply_wd(Linear(d_model, d_model * 3, bias=False))
        self.out_proj_depth = apply_wd(zero_init(Linear(d_model, d_model, bias=False)))

        self.dropout = nn.Dropout(dropout)

    def extra_repr(self):
        return f"d_head={self.d_head},"

    def forward(self, x, pos, cond, d_c):
        if d_c is None:
            raise ValueError("SpatioTemporalAttentionBlock requires d_c (depth of the volume).")

        B_slice, H, W, C = x.shape
        B = B_slice // d_c
        
        # 1. SPATIAL ATTENTION (operates on the batch of slices)
        skip_spatial = x
        x_spatial = self.norm_spatial(x, cond)
        qkv_spatial = self.qkv_proj_spatial(x_spatial)
        
        q, k, v = rearrange(qkv_spatial, "b h w (t nh e) -> t b nh (h w) e", t=3, e=self.d_head)
        
        pos_flat = rearrange(pos, "... h w e -> ... (h w) e").to(q.dtype)
        theta = self.pos_emb(pos_flat).movedim(-2, -3)
        
        q, k = scale_for_cosine_sim(q, k, self.scale_spatial[:, None, None], 1e-6)
        q = apply_rotary_emb_(q, theta)
        k = apply_rotary_emb_(k, theta)
        
        attn_out_spatial = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        attn_out_spatial = rearrange(attn_out_spatial, "b nh (h w) e -> b h w (nh e)", h=H, w=W)
        attn_out_spatial = self.dropout(attn_out_spatial)
        x_after_spatial = skip_spatial + self.out_proj_spatial(attn_out_spatial)

        # 2. TEMPORAL (DEPTH-WISE) ATTENTION
        skip_depth = x_after_spatial
        
        # Reshape for depth attention: group slices back into volumes
        # [B*d_c, H, W, C] -> [B, d_c, H, W, C]
        x_vol = x_after_spatial.view(B, d_c, H, W, C)
        # Permute to make depth the sequence dimension for each spatial token
        # [B, H, W, d_c, C]
        x_permuted = x_vol.permute(0, 2, 3, 1, 4).contiguous()
        # Create a batch of depth sequences: [B*H*W, d_c, C]
        x_depth_sequences = x_permuted.view(B * H * W, d_c, C)

        # The conditioning signal `cond` is per-slice. We need one for each new batch item.
        # Reshape cond to [B, d_c, C_cond] and select one representative cond per volume from the middle slice
        cond_reshaped = cond.view(B, d_c, -1)
        cond_for_depth = cond_reshaped[:, d_c // 2, :] # [B, C_cond]
        # Repeat for each spatial token location
        cond_for_depth = cond_for_depth.repeat_interleave(H * W, dim=0) # [B*H*W, C_cond]

        x_depth_norm = self.norm_depth(x_depth_sequences, cond_for_depth)
        qkv_depth = self.qkv_proj_depth(x_depth_norm)
        
        q_d, k_d, v_d = rearrange(qkv_depth, "b s (t nh e) -> t b nh s e", t=3, e=self.d_head)
        attn_out_depth = F.scaled_dot_product_attention(q_d, k_d, v_d, scale=None) # Use default scaling
        attn_out_depth = rearrange(attn_out_depth, "b nh s e -> b s (nh e)", s=d_c)
        attn_out_depth = self.dropout(attn_out_depth)
        attn_out_depth = self.out_proj_depth(attn_out_depth) # [B*H*W, C]

        # Reshape back to original slice format
        attn_out_depth_vol = attn_out_depth.view(B, H, W, d_c, C)
        attn_out_depth_permuted = attn_out_depth_vol.permute(0, 3, 1, 2, 4).contiguous()
        final_attn_out = attn_out_depth_permuted.view(B_slice, H, W, C)
        
        return skip_depth + final_attn_out




class GlobalTransformerLayer(nn.Module):
    def __init__(self, d_model, d_ff, d_head, cond_features, dropout=0.0):
        super().__init__()
        self.self_attn = SelfAttentionBlock(d_model, d_head, cond_features, dropout=dropout)
        self.ff = FeedForwardBlock(d_model, d_ff, cond_features, dropout=dropout)

    def forward(self, x, pos, cond, d_c=None): # Added d_c for consistent signature
        x = checkpoint(self.self_attn, x, pos, cond)
        x = checkpoint(self.ff, x, cond)
        return x


class NeighborhoodTransformerLayer(nn.Module):
    def __init__(self, d_model, d_ff, d_head, cond_features, kernel_size, dropout=0.0):
        super().__init__()
        self.self_attn = NeighborhoodSelfAttentionBlock(d_model, d_head, cond_features, kernel_size, dropout=dropout)
        self.ff = FeedForwardBlock(d_model, d_ff, cond_features, dropout=dropout)

    def forward(self, x, pos, cond, d_c=None): # Added d_c for consistent signature
        x = checkpoint(self.self_attn, x, pos, cond)
        x = checkpoint(self.ff, x, cond)
        return x


class ShiftedWindowTransformerLayer(nn.Module):
    def __init__(self, d_model, d_ff, d_head, cond_features, window_size, index, dropout=0.0):
        super().__init__()
        window_shift = window_size // 2 if index % 2 == 1 else 0
        self.self_attn = ShiftedWindowSelfAttentionBlock(d_model, d_head, cond_features, window_size, window_shift, dropout=dropout)
        self.ff = FeedForwardBlock(d_model, d_ff, cond_features, dropout=dropout)

    def forward(self, x, pos, cond, d_c=None): # Added d_c for consistent signature
        x = checkpoint(self.self_attn, x, pos, cond)
        x = checkpoint(self.ff, x, cond)
        return x


class SpatioTemporalTransformerLayer(nn.Module):
    def __init__(self, d_model, d_ff, d_head, cond_features, dropout=0.0):
        super().__init__()
        self.self_attn = SpatioTemporalAttentionBlock(d_model, d_head, cond_features, dropout=dropout)
        self.ff = FeedForwardBlock(d_model, d_ff, cond_features, dropout=dropout)

    def forward(self, x, pos, cond, d_c=None):
        if d_c is None:
            raise ValueError("SpatioTemporalTransformerLayer requires d_c (depth) to be passed.")
        x = checkpoint(self.self_attn, x, pos, cond, d_c)
        x = checkpoint(self.ff, x, cond)
        return x


class Level(nn.ModuleList):
    def forward(self, x, pos, cond, d_c):
        for layer in self:
            x = layer(x, pos, cond, d_c)
        return x


# Mapping network

class MappingFeedForwardBlock(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.up_proj = apply_wd(LinearGEGLU(d_model, d_ff, bias=False))
        self.dropout = nn.Dropout(dropout)
        self.down_proj = apply_wd(zero_init(Linear(d_ff, d_model, bias=False)))

    def forward(self, x):
        skip = x
        x = self.norm(x)
        x = self.up_proj(x)
        x = self.dropout(x)
        x = self.down_proj(x)
        return x + skip


class MappingNetwork(nn.Module):
    def __init__(self, n_layers, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.in_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList([MappingFeedForwardBlock(d_model, d_ff, dropout=dropout) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)

    def forward(self, x):
        x = self.in_norm(x)
        for block in self.blocks:
            x = block(x)
        x = self.out_norm(x)
        return x


# Token merging and splitting

class TokenMerge(nn.Module):
    def __init__(self, in_features, out_features, patch_size=(2, 2)):
        super().__init__()
        self.h = patch_size[0]
        self.w = patch_size[1]
        self.proj = apply_wd(Linear(in_features * self.h * self.w, out_features, bias=False))

    def forward(self, x):
        x = rearrange(x, "... (h nh) (w nw) e -> ... h w (nh nw e)", nh=self.h, nw=self.w)
        return self.proj(x)


class TokenSplitWithoutSkip(nn.Module):
    def __init__(self, in_features, out_features, patch_size=(2, 2)):
        super().__init__()
        self.h = patch_size[0]
        self.w = patch_size[1]
        self.proj = apply_wd(Linear(in_features, out_features * self.h * self.w, bias=False))

    def forward(self, x):
        x = self.proj(x)
        return rearrange(x, "... h w (nh nw e) -> ... (h nh) (w nw) e", nh=self.h, nw=self.w)


class TokenSplit(nn.Module):
    def __init__(self, in_features, out_features, patch_size=(2, 2)):
        super().__init__()
        self.h = patch_size[0]
        self.w = patch_size[1]
        self.proj = apply_wd(Linear(in_features, out_features * self.h * self.w, bias=False))
        self.fac = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, x, skip):
        x = self.proj(x)
        x = rearrange(x, "... h w (nh nw e) -> ... (h nh) (w nw) e", nh=self.h, nw=self.w)
        weight = self.fac.to(x.dtype)
        return torch.lerp(skip.to(x.dtype), x, weight)


class OverlapPatchMerge(TokenMerge):
    """Band-grouped overlapping-convolution patch embedding.

    Drop-in for the flat-linear ``TokenMerge`` used as ``patch_in``: it keeps the
    parent linear projection (so a warm-started ``patch_in.proj.weight`` still loads)
    and adds a zero-init overlapping-conv residual that gives the token intra-patch
    and cross-boundary spatial structure. The conv is depthwise per input channel
    (band-grouped), so it never smears the wavelet bands into each other, then a
    zero-init pointwise conv mixes bands into the token width. Because the pointwise
    conv starts at zero, the module is bit-identical to the parent linear at init.

    Input/output are channels-last ``(..., H, W, C)`` -> ``(..., H/ph, W/pw, width)``.
    """

    def __init__(self, in_features, out_features, patch_size=(8, 8), band_mult=8):
        super().__init__(in_features, out_features, patch_size)
        hidden = in_features * band_mult
        # Overlapping window: kernel 2P-1, stride P, padding P-1, so adjacent tokens
        # overlap by half their area (PVTv2-style). Depthwise -> band-grouped.
        kh, kw = 2 * self.h - 1, 2 * self.w - 1
        self.conv_dw = nn.Conv2d(
            in_features, hidden, kernel_size=(kh, kw), stride=(self.h, self.w),
            padding=(self.h - 1, self.w - 1), groups=in_features, bias=False,
        )
        self.conv_act = nn.GELU()
        self.conv_pw = nn.Conv2d(hidden, out_features, kernel_size=1, bias=False)
        nn.init.zeros_(self.conv_pw.weight)  # residual starts at zero -> init-parity

    def forward(self, x):
        merged = super().forward(x)  # (..., H/ph, W/pw, out)  flat-linear token
        lead = x.shape[:-3]
        h, w, c = x.shape[-3:]
        xc = x.reshape(-1, h, w, c).permute(0, 3, 1, 2)  # (N, C, H, W)
        res = self.conv_pw(self.conv_act(self.conv_dw(xc)))  # (N, out, H/ph, W/pw)
        res = res.permute(0, 2, 3, 1).reshape(*lead, merged.shape[-3], merged.shape[-2], merged.shape[-1])
        return merged + res.to(merged.dtype)


class PixelShufflePatchSplit(TokenSplitWithoutSkip):
    """Sub-pixel (depth-to-space) patch decoding.

    Drop-in for the flat-linear ``TokenSplitWithoutSkip`` used as ``patch_out``: it
    keeps the parent (zero-init) linear projection and adds a zero-init pixel-shuffle
    residual so one token no longer has to paint an entire ph x pw block from a single
    flat vector. A depthwise 3x3 conv gives the token-grid features spatial structure,
    a zero-init pointwise conv produces ``out_features * r^2`` channels, and
    ``PixelShuffle(r)`` reshapes them into spatially-structured intra-patch detail
    (ESPCN-style). Both the parent and the residual head start at zero, so the module
    is bit-identical (all-zero velocity) at init.

    Requires a square patch (ph == pw). Input/output are channels-last
    ``(..., H/ph, W/pw, width)`` -> ``(..., H, W, out_features)``.
    """

    def __init__(self, in_features, out_features, patch_size=(8, 8)):
        super().__init__(in_features, out_features, patch_size)
        if self.h != self.w:
            raise ValueError(f"PixelShufflePatchSplit needs a square patch, got {patch_size}.")
        r = self.h
        self.head_dw = nn.Conv2d(in_features, in_features, kernel_size=3, padding=1,
                                 groups=in_features, bias=False)
        self.head_act = nn.GELU()
        self.head_pw = nn.Conv2d(in_features, out_features * r * r, kernel_size=1, bias=False)
        nn.init.zeros_(self.head_pw.weight)  # residual starts at zero -> init-parity
        self.shuffle = nn.PixelShuffle(r)

    def forward(self, x):
        flat = super().forward(x)  # (..., H, W, out)  flat-linear decode
        lead = x.shape[:-3]
        h, w, c = x.shape[-3:]
        xc = x.reshape(-1, h, w, c).permute(0, 3, 1, 2)  # (N, width, H/ph, W/pw)
        res = self.shuffle(self.head_pw(self.head_act(self.head_dw(xc))))  # (N, out, H, W)
        res = res.permute(0, 2, 3, 1).reshape(*lead, flat.shape[-3], flat.shape[-2], flat.shape[-1])
        return flat + res.to(flat.dtype)


def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


class _NerfEmbedder(nn.Module):
    """Embed each sub-voxel: its noised value concatenated with a DCT coordinate code
    of its position within the patch (DeCo / PixNerD, arXiv:2511.19365)."""

    def __init__(self, in_channels, hidden, max_freqs):
        super().__init__()
        self.max_freqs = max_freqs
        self.embedder = Linear(in_channels + max_freqs ** 2, hidden, bias=True)
        self._cache = {}

    def _dct(self, p, device, dtype):
        key = (p, device, dtype)
        if key not in self._cache:
            pos = torch.linspace(0, 1, p, device=device, dtype=dtype)
            pos_y, pos_x = torch.meshgrid(pos, pos, indexing="ij")
            pos_x = pos_x.reshape(-1, 1, 1)
            pos_y = pos_y.reshape(-1, 1, 1)
            freqs = torch.linspace(0, self.max_freqs, self.max_freqs, device=device, dtype=dtype)
            fx, fy = freqs[None, :, None], freqs[None, None, :]
            coeffs = (1 + fx * fy) ** -1
            dct = (torch.cos(pos_x * fx * math.pi) * torch.cos(pos_y * fy * math.pi) * coeffs)
            self._cache[key] = dct.reshape(1, -1, self.max_freqs ** 2)
        return self._cache[key]

    def forward(self, inputs):  # inputs: (BL, p2, in_channels)
        bl, p2, _ = inputs.shape
        p = int(round(p2 ** 0.5))
        dct = self._dct(p, inputs.device, inputs.dtype).expand(bl, -1, -1)
        return self.embedder(torch.cat([inputs, dct], dim=-1))


class _ResBlockAdaLN(nn.Module):
    """Per-sub-voxel residual MLP, AdaLN-modulated by the coarse-token condition."""

    def __init__(self, channels):
        super().__init__()
        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(Linear(channels, channels), nn.SiLU(), Linear(channels, channels))
        self.adaLN = nn.Sequential(nn.SiLU(), Linear(channels, 3 * channels))

    def forward(self, x, y):
        shift, scale, gate = self.adaLN(y).chunk(3, dim=-1)
        h = self.mlp(_modulate(self.in_ln(x), shift, scale))
        return x + gate * h


class DeCoHFDecodeHead(nn.Module):
    """DeCo high-frequency decode branch (arXiv:2511.19365).

    Keeps the hourglass as the low-frequency / semantic stream and adds a per-sub-voxel
    coordinate-MLP decoder that reads the FULL-RESOLUTION noised input (the lever DeCo's
    ablation shows is required for HF: a coarse-grid-only decode plateaus). Each sub-voxel
    embeds its noised value + a DCT coordinate code, then passes through residual MLP
    blocks AdaLN-modulated by the per-sub-voxel projection of its coarse token's semantic
    vector. Predicts a velocity residual added to the patch decode. The final layer is
    zero-init, so at initialization the branch is identity (bit-identical baseline, and a
    PI-resized / pixel-shuffle warm-start still loads).

    Channels-last: x_in (N, H, W, in_channels), s (N, H/ph, W/pw, cond_dim) ->
    (N, H, W, out_channels).
    """

    def __init__(self, in_channels, out_channels, cond_dim, patch_size, model_channels=64, num_blocks=3, max_freqs=8):
        super().__init__()
        self.ph, self.pw = patch_size
        self.p2 = self.ph * self.pw
        self.embed = _NerfEmbedder(in_channels, model_channels, max_freqs)
        self.cond_embed = Linear(cond_dim, self.p2 * model_channels, bias=True)
        self.blocks = nn.ModuleList([_ResBlockAdaLN(model_channels) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.out_linear = Linear(model_channels, out_channels, bias=True)
        # Zero-init the AdaLN gates (each block identity at init) and the output layer
        # (whole branch outputs zero at init -> init-parity / warm-start safe).
        for b in self.blocks:
            nn.init.zeros_(b.adaLN[-1].weight)
            nn.init.zeros_(b.adaLN[-1].bias)
        nn.init.zeros_(self.out_linear.weight)
        nn.init.zeros_(self.out_linear.bias)

    def forward(self, x_in, s):
        n, H, W, _ = x_in.shape
        ht, wt = s.shape[-3], s.shape[-2]
        sub = rearrange(x_in, "n (ht ph) (wt pw) c -> (n ht wt) (ph pw) c", ph=self.ph, pw=self.pw)
        x = self.embed(sub)                                   # (BL, p2, model_channels)
        y = self.cond_embed(s.reshape(n * ht * wt, -1)).view(n * ht * wt, self.p2, -1)
        for blk in self.blocks:
            x = blk(x, y)
        x = self.out_linear(self.out_norm(x))                 # (BL, p2, out_channels)
        return rearrange(x, "(n ht wt) (ph pw) c -> n (ht ph) (wt pw) c",
                         n=n, ht=ht, wt=wt, ph=self.ph, pw=self.pw)


# Configuration

@dataclass
class GlobalAttentionSpec:
    d_head: int


@dataclass
class SpatioTemporalAttentionSpec:
    d_head: int


@dataclass
class NeighborhoodAttentionSpec:
    d_head: int
    kernel_size: int


@dataclass
class ShiftedWindowAttentionSpec:
    d_head: int
    window_size: int


@dataclass
class LevelSpec:
    depth: int
    width: int
    d_ff: int
    self_attn: Union[GlobalAttentionSpec, NeighborhoodAttentionSpec, ShiftedWindowAttentionSpec, SpatioTemporalAttentionSpec]
    dropout: float


@dataclass
class MappingSpec:
    depth: int
    width: int
    d_ff: int
    dropout: float


# Model class

class ImageTransformerDenoiserModelV2(nn.Module):
    def __init__(self, levels, mapping, in_channels, out_channels, patch_size, num_classes=0, mapping_cond_dim=0, initial_slice_hw=(112, 112),
                 patch_embed="linear", patch_decode="linear", patch_embed_band_mult=8,
                 hf_decode="none", hf_model_channels=64, hf_num_blocks=3, hf_max_freqs=8):
        super().__init__()
        self.num_classes = num_classes

        if patch_embed == "overlap_conv":
            self.patch_in = OverlapPatchMerge(in_channels, levels[0].width, patch_size, band_mult=patch_embed_band_mult)
        elif patch_embed == "linear":
            self.patch_in = TokenMerge(in_channels, levels[0].width, patch_size)
        else:
            raise ValueError(f"unsupported patch_embed '{patch_embed}' (linear | overlap_conv)")

        self.time_emb = layers.FourierFeatures(1, mapping.width)
        self.time_in_proj = Linear(mapping.width, mapping.width, bias=False)
        self.aug_emb = layers.FourierFeatures(9, mapping.width)
        self.aug_in_proj = Linear(mapping.width, mapping.width, bias=False)
        self.class_emb = nn.Embedding(num_classes, mapping.width) if num_classes else None
        self.mapping_cond_in_proj = Linear(mapping_cond_dim, mapping.width, bias=False) if mapping_cond_dim else None
        self.mapping = tag_module(MappingNetwork(mapping.depth, mapping.width, mapping.d_ff, dropout=mapping.dropout), "mapping")

        self.down_levels, self.up_levels = nn.ModuleList(), nn.ModuleList()
        for i, spec in enumerate(levels):
            if isinstance(spec.self_attn, GlobalAttentionSpec):
                layer_factory = lambda _: GlobalTransformerLayer(spec.width, spec.d_ff, spec.self_attn.d_head, mapping.width, dropout=spec.dropout)
            
            elif isinstance(spec.self_attn, SpatioTemporalAttentionSpec):
                layer_factory = lambda i: SpatioTemporalTransformerLayer(spec.width, spec.d_ff, spec.self_attn.d_head, mapping.width, dropout=spec.dropout)
            
            elif isinstance(spec.self_attn, NeighborhoodAttentionSpec):
                layer_factory = lambda _: NeighborhoodTransformerLayer(spec.width, spec.d_ff, spec.self_attn.d_head, mapping.width, spec.self_attn.kernel_size, dropout=spec.dropout)
            
            elif isinstance(spec.self_attn, ShiftedWindowAttentionSpec):
                layer_factory = lambda i: ShiftedWindowTransformerLayer(spec.width, spec.d_ff, spec.self_attn.d_head, mapping.width, spec.self_attn.window_size, i, dropout=spec.dropout)
            
            else:
                raise ValueError(f"unsupported self attention spec {spec.self_attn}")

            if i < len(levels) - 1:
                self.down_levels.append(Level([layer_factory(i) for i in range(spec.depth)]))
                self.up_levels.append(Level([layer_factory(i + spec.depth) for i in range(spec.depth)]))
            else:
                self.mid_level = Level([layer_factory(i) for i in range(spec.depth)])

        self.merges = nn.ModuleList([TokenMerge(spec_1.width, spec_2.width) for spec_1, spec_2 in zip(levels[:-1], levels[1:])])
        self.splits = nn.ModuleList([TokenSplit(spec_2.width, spec_1.width) for spec_1, spec_2 in zip(levels[:-1], levels[1:])])

        self.out_norm = RMSNorm(levels[0].width)
        if patch_decode == "pixel_shuffle":
            self.patch_out = PixelShufflePatchSplit(levels[0].width, out_channels, patch_size)
        elif patch_decode == "linear":
            self.patch_out = TokenSplitWithoutSkip(levels[0].width, out_channels, patch_size)
        else:
            raise ValueError(f"unsupported patch_decode '{patch_decode}' (linear | pixel_shuffle)")
        nn.init.zeros_(self.patch_out.proj.weight)

        if hf_decode == "deco":
            self.hf_head = DeCoHFDecodeHead(in_channels, out_channels, levels[0].width, patch_size,
                                            model_channels=hf_model_channels, num_blocks=hf_num_blocks,
                                            max_freqs=hf_max_freqs)
        elif hf_decode == "none":
            self.hf_head = None
        else:
            raise ValueError(f"unsupported hf_decode '{hf_decode}' (none | deco)")

    def param_groups(self, base_lr=5e-4, mapping_lr_scale=1 / 3):
        wd = filter_params(lambda tags: "wd" in tags and "mapping" not in tags, self)
        no_wd = filter_params(lambda tags: "wd" not in tags and "mapping" not in tags, self)
        mapping_wd = filter_params(lambda tags: "wd" in tags and "mapping" in tags, self)
        mapping_no_wd = filter_params(lambda tags: "wd" not in tags and "mapping" in tags, self)
        groups = [
            {"params": list(wd), "lr": base_lr},
            {"params": list(no_wd), "lr": base_lr, "weight_decay": 0.0},
            {"params": list(mapping_wd), "lr": base_lr * mapping_lr_scale},
            {"params": list(mapping_no_wd), "lr": base_lr * mapping_lr_scale, "weight_decay": 0.0}
        ]
        return groups

    def forward(self, x, sigma, aug_cond=None, class_cond=None, mapping_cond=None, d_c=None):
        # Patching
        x = x.movedim(-3, -1)
        x_in = x  # full-resolution noised input, kept for the DeCo HF decode branch
        x = self.patch_in(x)
        # TODO: pixel aspect ratio for nonsquare patches
        pos = make_axial_pos(x.shape[-3], x.shape[-2], device=x.device).view(x.shape[-3], x.shape[-2], 2)

        # Mapping network
        if class_cond is None and self.class_emb is not None:
            raise ValueError("class_cond must be specified if num_classes > 0")
        if mapping_cond is None and self.mapping_cond_in_proj is not None:
            raise ValueError("mapping_cond must be specified if mapping_cond_dim > 0")

        c_noise = torch.log(sigma) / 4
        time_emb = self.time_in_proj(self.time_emb(c_noise[..., None]))
        aug_cond = x.new_zeros([x.shape[0], 9]) if aug_cond is None else aug_cond
        aug_emb = self.aug_in_proj(self.aug_emb(aug_cond))
        class_emb = self.class_emb(class_cond) if self.class_emb is not None else 0
        mapping_emb = self.mapping_cond_in_proj(mapping_cond) if self.mapping_cond_in_proj is not None else 0
        cond = self.mapping(time_emb + aug_emb + class_emb + mapping_emb)

        # Hourglass transformer
        skips, poses = [], []
        for down_level, merge in zip(self.down_levels, self.merges):
            x = down_level(x, pos, cond, d_c)
            skips.append(x)
            poses.append(pos)
            x = merge(x)
            pos = downscale_pos(pos)

        x = self.mid_level(x, pos, cond, d_c)

        for up_level, split, skip, pos in reversed(list(zip(self.up_levels, self.splits, skips, poses))):
            x = split(x, skip)
            x = up_level(x, pos, cond, d_c)

        # Unpatching
        x = self.out_norm(x)
        s_tokens = x  # coarse semantic tokens (N, H/ph, W/pw, width)
        x = self.patch_out(x)
        if self.hf_head is not None:
            x = x + self.hf_head(x_in, s_tokens)
        x = x.movedim(-1, -3)

        return x

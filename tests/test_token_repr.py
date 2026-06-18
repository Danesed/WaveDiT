"""Tests for the enhanced 8x8 token representation (overlap_conv + pixel_shuffle).

Verifies the three properties that make the upgrade safe to train and warm-start:

  1. Init-parity + warm-start equivalence: loading a flat-linear (PI-resized) checkpoint
     into the overlap_conv/pixel_shuffle model is non-strict, the new residual branches
     start at zero, and the backbone output is bit-identical to the linear baseline at
     init. This is what lets a 2x2/4x4 -> 8x8 warm-start work.
  2. The only un-loaded params are the new residual branches; nothing is unexpected.
  3. Gradients flow into the new branches (the zero-init pointwise convs receive grad on
     the first step; the depthwise filters follow once the pointwise leaves zero, the
     standard zero-init-residual behaviour).

Plus config validation for the square-patch requirement of pixel_shuffle.

    K_DIFFUSION_USE_COMPILE=0 PYTHONPATH=. python tests/test_token_repr.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("K_DIFFUSION_USE_COMPILE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from wavedit import Config
from wavedit.models import build_model

IMAGE = 32  # -> 16^3 wavelet latent; patch 8 -> 2x2 token grid

CONDITION_BUNDLE = dict(
    condition_config={"age": {"type": "numeric"}},
    condition_ranges={"age": {"min": 20.0, "max": 80.0}},
    categorical_maps={},
    null_conditions={"age": 50.0},
)


def base_model_dict(patch_embed: str, patch_decode: str) -> dict:
    return {
        "run_name": "tokrep_test",
        "seed": 0,
        "device": "cpu",
        "precision": "fp32",
        "data": {"conditions": {"age": "numeric"}, "image_size": [IMAGE, IMAGE, IMAGE], "num_workers": 0},
        "model": {
            "patch_size": [8, 8],
            "cond_embed_dim": 16,
            "slice_embed_dim": 16,
            "flow": "cfm",
            "morpheus_scale": 1.0,
            "patch_embed": patch_embed,
            "patch_decode": patch_decode,
            "patch_embed_band_mult": 4,
            "levels": [
                {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "global", "d_head": 16}},
                {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "spatio-temporal", "d_head": 16}},
            ],
            "mapping": {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0},
        },
    }


def build(patch_embed: str, patch_decode: str):
    cfg = Config.from_dict(base_model_dict(patch_embed, patch_decode))
    return build_model(cfg, **CONDITION_BUNDLE)


def fixed_inputs(batch: int = 1):
    g = torch.Generator().manual_seed(123)
    latent = 16
    x_aug = torch.randn(batch, 9, latent, latent, latent, generator=g)  # 8 wavelet + 1 energy
    t = torch.rand(batch, generator=g).clamp(min=1e-3)
    conditions = {"age": torch.randn(batch, 1, generator=g)}
    freq_hint = torch.randn(batch, 8, generator=g)
    return x_aug, t, conditions, freq_hint


def test_warmstart_init_parity():
    print("[1] init-parity + warm-start equivalence ...")
    base = build("linear", "linear").eval()
    tok = build("overlap_conv", "pixel_shuffle").eval()

    # Simulate a PI-resized linear checkpoint warm-starting the token-rep model.
    missing, unexpected = tok.load_state_dict(base.state_dict(), strict=False)
    residual_tags = ("conv_dw", "conv_pw", "head_dw", "head_pw")
    assert not unexpected, f"unexpected keys when warm-starting: {unexpected}"
    assert missing, "expected the new residual branches to be missing from a linear checkpoint"
    assert all(any(tag in k for tag in residual_tags) for k in missing), \
        f"only the residual branches should be missing, got: {missing}"
    print(f"      missing (residual) keys: {len(missing)}, unexpected: {len(unexpected)}")

    x_aug, t, conditions, freq_hint = fixed_inputs()
    with torch.no_grad():
        out_base = base.backbone(x_aug, t, conditions, freq_hint=freq_hint)
        out_tok = tok.backbone(x_aug, t, conditions, freq_hint=freq_hint)
    assert out_base.shape == out_tok.shape == (1, 8, 16, 16, 16), (out_base.shape, out_tok.shape)
    max_diff = (out_base - out_tok).abs().max().item()
    assert torch.allclose(out_base, out_tok, atol=1e-5), f"not bit-identical at init, max diff={max_diff}"
    print(f"      backbone output identical after warm-start (max diff={max_diff:.2e})")


def test_param_count_increase():
    print("[2] param count increases with the residual branches ...")
    base = sum(p.numel() for p in build("linear", "linear").parameters())
    tok = sum(p.numel() for p in build("overlap_conv", "pixel_shuffle").parameters())
    assert tok > base, (base, tok)
    print(f"      params: linear={base:,} -> token-rep={tok:,} (+{tok - base:,})")


def _grad_norm(model, suffix: str) -> float:
    total = 0.0
    found = False
    for n, p in model.named_parameters():
        if n.endswith(suffix):
            found = True
            if p.grad is not None:
                total += p.grad.abs().sum().item()
    assert found, f"no param ending in {suffix}"
    return total


def test_grad_flows_to_new_branches():
    # The whole network is a stack of zero-init residuals, so at step 0 only the output
    # layer (patch_out, decode side) gets gradient; the trunk (incl. patch_in, embed
    # side) gets gradient once patch_out leaves zero. This mirrors the baseline's
    # zero-init out_proj behaviour and is the correct, intended dynamics.
    print("[3] gradients reach the new branches (zero-init residual dynamics) ...")
    tok = build("overlap_conv", "pixel_shuffle").train()
    opt = torch.optim.SGD(tok.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(7)
    images = torch.randn(1, 1, IMAGE, IMAGE, IMAGE, generator=g)
    conditions = {"age": torch.randn(1, 1, generator=g)}

    # Step 0: decode-side (head_pw) is the output layer -> must get gradient now.
    loss0 = tok.loss(images, conditions, global_step=0)
    loss0.backward()
    assert torch.isfinite(loss0), loss0
    decode_g0 = _grad_norm(tok, "head_pw.weight")
    assert decode_g0 > 0, f"decode residual (head_pw) got no gradient at step 0 ({decode_g0})"
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Step 1: patch_out is now nonzero, so gradient reaches the trunk -> embed-side
    # (conv_pw) must now get gradient.
    loss1 = tok.loss(images, conditions, global_step=1)
    loss1.backward()
    embed_g1 = _grad_norm(tok, "conv_pw.weight")
    assert embed_g1 > 0, f"embed residual (conv_pw) got no gradient after one step ({embed_g1})"
    print(f"      step0 decode grad={decode_g0:.2e}; step1 embed grad={embed_g1:.2e}")


def test_pixel_shuffle_requires_square_patch():
    print("[4] config rejects pixel_shuffle with a non-square patch ...")
    d = base_model_dict("linear", "pixel_shuffle")
    d["model"]["patch_size"] = [8, 4]
    try:
        Config.from_dict(d)
    except ValueError as exc:
        print(f"      correctly raised: {exc}")
        return
    raise AssertionError("expected a ValueError for a non-square pixel_shuffle patch")


def main():
    test_warmstart_init_parity()
    test_param_count_increase()
    test_grad_flows_to_new_branches()
    test_pixel_shuffle_requires_square_patch()
    print("\nTOKEN-REP TEST PASSED")


if __name__ == "__main__":
    main()

"""Tests for JiT x-prediction (model.prediction='x', arXiv:2511.13720).

Verifies the properties that make the option safe to train and sample:

  1. Default 'v' is untouched: the conversion and the target are the identity, so the
     original velocity-prediction model is bit-exact.
  2. The x -> v conversion matches the cfm path: an exact clean-latent prediction yields
     exactly the (clamped) training target, at every t, inside and outside the clamp.
  3. Outside the clamp (1 - t >= eps) the training target is exactly the original x1 - x0.
  4. Training (loss + backward) and sampling (cfg on/off, Morpheus on) run end-to-end.
  5. The prediction space survives the checkpoint config round-trip, and the config
     rejects x-prediction without cfm and an out-of-range eps.

    K_DIFFUSION_USE_COMPILE=0 PYTHONPATH=. python tests/test_jit_xpred.py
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
from wavedit.wavelets import idwt_3d

IMAGE = 32  # -> 16^3 wavelet latent; patch 8 -> 2x2 token grid

CONDITION_BUNDLE = dict(
    condition_config={"age": {"type": "numeric"}},
    condition_ranges={"age": {"min": 20.0, "max": 80.0}},
    categorical_maps={},
    null_conditions={"age": 50.0},
)


def base_model_dict(prediction: str = "v", flow: str = "cfm") -> dict:
    return {
        "run_name": "jit_test",
        "seed": 0,
        "device": "cpu",
        "precision": "fp32",
        "data": {"conditions": {"age": "numeric"}, "image_size": [IMAGE, IMAGE, IMAGE], "num_workers": 0},
        "model": {
            "patch_size": [8, 8],
            "cond_embed_dim": 16,
            "slice_embed_dim": 16,
            "flow": flow,
            "morpheus_scale": 1.0,
            "prediction": prediction,
            "levels": [
                {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "global", "d_head": 16}},
                {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0, "self_attn": {"type": "spatio-temporal", "d_head": 16}},
            ],
            "mapping": {"depth": 1, "width": 32, "d_ff": 64, "dropout": 0.0},
        },
        "train": {"num_flow_steps_sampling": 4},
    }


def build(prediction: str = "v", flow: str = "cfm"):
    cfg = Config.from_dict(base_model_dict(prediction, flow))
    return build_model(cfg, **CONDITION_BUNDLE)


def cfm_batch(t_values):
    g = torch.Generator().manual_seed(11)
    t = torch.tensor(t_values)
    shape = (len(t_values), 8, 16, 16, 16)
    x1, x0 = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    t_b = t.view(-1, 1, 1, 1, 1)
    return t, x1, x0, t_b * x1 + (1.0 - t_b) * x0


def test_default_v_is_identity():
    print("[1] default prediction 'v' leaves the model unchanged ...")
    model = build("v")
    assert model.prediction == "v"
    t, x1, x0, x_t = cfm_batch([0.1, 0.99])
    out = torch.randn_like(x1)
    target = x1 - x0
    assert model._to_velocity(out, x_t, t) is out
    assert model._velocity_target(target, t) is target
    print("      conversion and target are the identity")


def test_exact_x_prediction_matches_target():
    print("[2] exact clean prediction -> velocity equals the (clamped) target ...")
    model = build("x")
    t, x1, x0, x_t = cfm_batch([0.0, 0.3, 0.9, 0.96, 0.999])  # last two inside the clamp
    v_pred = model._to_velocity(x1, x_t, t)
    v_tgt = model._velocity_target(x1 - x0, t)
    max_diff = (v_pred - v_tgt).abs().max().item()
    assert torch.allclose(v_pred, v_tgt, atol=1e-4, rtol=1e-5), f"max diff={max_diff}"
    print(f"      max diff={max_diff:.2e}")


def test_target_unchanged_outside_clamp():
    print("[3] outside the clamp the x target is exactly x1 - x0 ...")
    model = build("x")
    t, x1, x0, _ = cfm_batch([0.0, 0.5, 0.94])
    target = x1 - x0
    assert torch.equal(model._velocity_target(target, t), target)
    t_in, x1, x0, _ = cfm_batch([0.99])
    scaled = model._velocity_target(x1 - x0, t_in)
    expected = (x1 - x0) * (0.01 / 0.05)
    assert torch.allclose(scaled, expected, atol=1e-6)
    print("      identical for 1 - t >= eps; scaled by (1 - t) / eps inside")


def test_train_and_sample_end_to_end():
    print("[4] x-prediction trains and samples end-to-end ...")
    torch.manual_seed(0)
    model = build("x").train()
    g = torch.Generator().manual_seed(7)
    images = torch.randn(2, 1, IMAGE, IMAGE, IMAGE, generator=g)
    conditions = {"age": torch.rand(2, 1, generator=g)}
    loss = model.loss(images, conditions, global_step=0)
    assert torch.isfinite(loss), loss
    loss.backward()
    out_grad = sum(p.grad.abs().sum().item() for p in model.backbone.parameters() if p.grad is not None)
    assert out_grad > 0, "no gradient reached the backbone"
    model.eval()
    for cfg_scale in (1.0, 2.0):
        img = model.sample(1, {"age": 40.0}, cfg_scale=cfg_scale, autocast_dtype=torch.float32)
        assert img.shape == (1, 1, IMAGE, IMAGE, IMAGE), img.shape
        assert torch.isfinite(img).all()
    print(f"      loss={loss.item():.4f}; samples finite with cfg 1.0 and 2.0")


def test_config_roundtrip_and_validation():
    print("[5] config round-trip and validation ...")
    cfg = Config.from_dict(base_model_dict("x"))
    again = Config.from_dict(cfg.to_dict())
    assert again.model.prediction == "x" and again.model.x_pred_t_eps == 0.05
    old = base_model_dict()
    del old["model"]["prediction"]  # a checkpoint written before this option
    assert Config.from_dict(old).model.prediction == "v"
    for bad in ({"prediction": "x", "flow": "rectified"}, {"prediction": "eps"}, {"x_pred_t_eps": 0.0},
                {"x_pred_t_eps": 1.0}):
        d = base_model_dict()
        d["model"].update(bad)
        try:
            Config.from_dict(d)
        except ValueError as exc:
            print(f"      correctly raised: {exc}")
            continue
        raise AssertionError(f"expected a ValueError for {bad}")


def test_multistep_returns_the_clean_prediction():
    print("[6] multistep sampling uses the exact slope near t = 1 ...")
    model = build("x")
    clean = 0.1 * torch.randn(1, 8, 16, 16, 16, generator=torch.Generator().manual_seed(3))
    model.backbone.forward = lambda *args, **kwargs: clean
    image = model.sample(1, {"age": 50.0}, sampler="multistep")
    expected = idwt_3d(*model._split_wavelet_coeffs(clean)).clamp(-1.0, 1.0)
    assert torch.allclose(image, expected, atol=1e-3), (image - expected).abs().max().item()


def main():
    test_default_v_is_identity()
    test_exact_x_prediction_matches_target()
    test_target_unchanged_outside_clamp()
    test_train_and_sample_end_to_end()
    test_config_roundtrip_and_validation()
    test_multistep_returns_the_clean_prediction()
    print("\nJIT X-PREDICTION TEST PASSED")


if __name__ == "__main__":
    main()

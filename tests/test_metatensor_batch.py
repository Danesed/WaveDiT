"""Training batches from MONAI augmentations are passed to the model as plain tensors.

MONAI transforms (RandRotate, ...) return MetaTensor. If a MetaTensor reaches the model, every call to the
torch.compile'd HDiT leaf functions is a Dynamo graph break and they run unfused. The trainer converts the
batch with as_tensor(); this test checks that the conversion is exact: same values, same loss, identical
gradients.

    K_DIFFUSION_USE_COMPILE=0 PYTHONPATH=. python tests/test_metatensor_batch.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("K_DIFFUSION_USE_COMPILE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from monai.data import MetaTensor

from wavedit.training.trainer import _plain_tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_jit_xpred import IMAGE, build  # noqa: E402


def test_conversion_is_exact():
    print("[1] MetaTensor -> plain tensor keeps the values ...")
    x = MetaTensor(torch.randn(2, 1, 4, 4, 4))
    y = _plain_tensor(x)
    assert type(y) is torch.Tensor and torch.equal(y, x.as_tensor())
    t = torch.randn(3)
    assert _plain_tensor(t) is t


def test_loss_and_gradients_identical():
    print("[2] same loss and identical gradients for a MetaTensor batch and its plain tensor ...")
    g = torch.Generator().manual_seed(7)
    images = torch.randn(2, 1, IMAGE, IMAGE, IMAGE, generator=g)
    conditions = {"age": torch.rand(2, 1, generator=g)}
    results = []
    for inp in (_plain_tensor(MetaTensor(images.clone())), images.clone()):
        torch.manual_seed(0)
        model = build("v").train()
        torch.manual_seed(3)
        loss = model.loss(inp, conditions, global_step=0)
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        results.append((loss.item(), grads))
    assert results[0][0] == results[1][0], results
    assert torch.equal(results[0][1], results[1][1])
    print(f"      loss={results[0][0]:.6f} in both cases; gradients identical")


def main():
    test_conversion_is_exact()
    test_loss_and_gradients_identical()
    print("\nMETATENSOR BATCH TEST PASSED")


if __name__ == "__main__":
    main()

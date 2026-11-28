"""Quick GPU smoke test for the FreqDINO port (freqdino_model.py,
train_zone_segmentation_freqdino.py) before committing to the full
50-epoch run -- same convention as smoke_test_stage2.py. Checks: real
backbone + checkpoint load, forward producing both heads at the right
shapes, boundary-target generation, combined loss backward, and
predict()'s interface.
"""
import sys
import traceback

DINOV3_ROOT = "/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3"
sys.path.insert(0, DINOV3_ROOT)

import torch
import torch.nn.functional as F


def test_freqdino():
    print("=== FreqDINO: backbone + module stack construction + forward/backward ===", flush=True)
    from train_zone_segmentation_freqdino import build_backbone, make_boundary_target
    from freqdino_model import FreqDINOModel

    ckpt = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    backbone = build_backbone(ckpt, "cuda")
    print("backbone loaded and frozen", flush=True)

    model = FreqDINOModel(backbone, img_size=224, feat_dim=1024, n_classes=5).to("cuda")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M total", flush=True)
    assert n_trainable < n_total, "nothing is frozen -- backbone leaked into trainable params"
    assert n_trainable > 0, "nothing is trainable -- module stack didn't register params"

    x = torch.randn(2, 3, 224, 224, device="cuda")
    y = torch.randint(0, 5, (2, 224, 224), device="cuda")

    mask_logits, boundary_logits = model(x)
    print(f"mask_logits shape: {mask_logits.shape}, boundary_logits shape: {boundary_logits.shape}", flush=True)
    assert mask_logits.shape[1] == 5, f"expected 5 mask classes, got {mask_logits.shape[1]}"
    assert boundary_logits.shape[1] == 1, f"expected 1 boundary channel, got {boundary_logits.shape[1]}"
    assert mask_logits.shape[-2:] == (224, 224), f"expected decoder to reach 224x224 natively (14x16=224), got {mask_logits.shape[-2:]}"

    boundary_target = make_boundary_target(y)
    print(f"boundary_target shape: {boundary_target.shape}, "
          f"fraction=1: {boundary_target.mean().item():.3f} (should be a small positive fraction, not 0 or 1)", flush=True)
    assert 0.0 < boundary_target.mean().item() < 1.0, "boundary target is degenerate (all-0 or all-1) on random labels"

    from train_zone_segmentation_head import soft_dice_loss
    mask_loss = F.cross_entropy(mask_logits, y) + soft_dice_loss(mask_logits, y, 5)
    boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target)
    loss = mask_loss + 0.3 * boundary_loss
    loss.backward()
    print(f"backward OK, mask_loss={mask_loss.item():.4f} boundary_loss={boundary_loss.item():.4f} total={loss.item():.4f}", flush=True)

    grad_norms = {n: p.grad.norm().item() for n, p in model.named_parameters()
                  if p.requires_grad and p.grad is not None}
    n_zero_grad = sum(1 for n, p in model.named_parameters() if p.requires_grad and p.grad is None)
    print(f"{len(grad_norms)} trainable params got gradients, {n_zero_grad} did not (should be 0)", flush=True)
    assert n_zero_grad == 0, "some trainable params got no gradient -- a branch is disconnected from the loss"

    with torch.no_grad():
        pred = model.predict(x, rescale_to=(224, 224))
    print(f"predict() output shape: {pred.shape}", flush=True)
    assert pred.shape == (2, 5, 224, 224)

    print("FREQDINO SMOKE TEST: PASS", flush=True)


if __name__ == "__main__":
    try:
        test_freqdino()
    except Exception:
        print("FREQDINO SMOKE TEST: FAILED", flush=True)
        traceback.print_exc()
        sys.exit(1)

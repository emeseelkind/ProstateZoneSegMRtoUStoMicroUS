"""Quick GPU smoke test for both Stage 2(b) and 2(c) model construction +
a single forward/backward pass, before committing to the full multi-hour
jobs. Run as its own short SLURM job (submit_smoke_test.sh) -- this login
node has no GPU to test on directly.
"""
import sys
import traceback

DINOV3_ROOT = "/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3"
sys.path.insert(0, DINOV3_ROOT)
# dinov3/dinov3/train/train.py does bare `from monitor_ import ...` and
# `from debug_training import ...` (not package-relative imports) --
# these only resolve if train.py's OWN directory is on sys.path, which
# happens automatically when running it as a script from within that
# directory but not via a package import like `dinov3.train.ssl_meta_arch`
# (confirmed: this exact failure is what killed smoke_test job 7861631).
sys.path.insert(0, DINOV3_ROOT + "/dinov3/train")

import torch
import torch.nn.functional as F


def test_stage2c():
    print("=== Stage 2(c): segmentation head construction + forward/backward ===", flush=True)
    from dinov3.hub.backbones import dinov3_vitl16
    from dinov3.eval.segmentation.models import build_segmentation_decoder, BackboneLayersSet

    backbone = dinov3_vitl16(pretrained=False)
    ckpt = "/datasets/exactvu_pca/checkpoint_store/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    state = torch.load(ckpt, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    msg = backbone.load_state_dict(state, strict=False)
    print("backbone checkpoint load message:", msg, flush=True)

    model = build_segmentation_decoder(
        backbone_model=backbone,
        backbone_out_layers=BackboneLayersSet.FOUR_EVEN_INTERVALS,
        decoder_type="linear",
        num_classes=5,
        autocast_dtype=torch.bfloat16,
    )
    model.to("cuda")
    print("model moved to cuda", flush=True)

    x = torch.randn(2, 3, 224, 224, device="cuda")
    y = torch.randint(0, 5, (2, 224, 224), device="cuda")

    logits = model.forward(x)
    print("forward output shape:", logits.shape, flush=True)
    logits_up = F.interpolate(logits, size=(224, 224), mode="bilinear", align_corners=False)
    loss = F.cross_entropy(logits_up, y)
    loss.backward()
    print(f"backward OK, loss={loss.item():.4f}", flush=True)

    with torch.no_grad():
        pred = model.predict(x, rescale_to=(224, 224))
    print("predict() output shape:", pred.shape, flush=True)
    print("STAGE 2(c) SMOKE TEST: PASS", flush=True)


def test_stage2b_arch():
    print("=== Stage 2(b): SSLMetaArch construction from the adapted config ===", flush=True)
    from omegaconf import OmegaConf
    from dinov3.train.ssl_meta_arch import SSLMetaArch

    cfg_path = "/home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS/configs/dinov3_microus_ssl.yaml"
    cfg = OmegaConf.load(cfg_path)
    with torch.device("meta"):
        model = SSLMetaArch(cfg)
    print("SSLMetaArch constructed OK (meta device)", flush=True)
    print("STAGE 2(b) ARCH SMOKE TEST: PASS", flush=True)


if __name__ == "__main__":
    failures = []
    for name, fn in [("stage2c", test_stage2c), ("stage2b_arch", test_stage2b_arch)]:
        try:
            fn()
        except Exception:
            print(f"{name} FAILED:", flush=True)
            traceback.print_exc()
            failures.append(name)

    if failures:
        print(f"\nSMOKE TEST SUMMARY: FAILED ({', '.join(failures)})", flush=True)
        sys.exit(1)
    else:
        print("\nSMOKE TEST SUMMARY: ALL PASS", flush=True)

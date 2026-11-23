"""Consolidates Stage 2(b)'s sharded PyTorch Distributed Checkpoint (DCP)
output into a plain backbone-only state_dict, loadable with a simple
`torch.load()` -- exactly the "known uncertainty" flagged in
train_zone_segmentation_head.py's own docstring, now resolved for real.

Why this step exists: Stage 2(b)'s checkpoints
(dinov3/local_dino/ckpt/<iteration>/) are NOT plain torch.save() files --
confirmed directly (`ls` on ckpt/29999/ shows `__0_0.distcp` +
`.metadata`, PyTorch's distributed/sharded checkpoint format, needs
`torch.distributed.checkpoint.load`, not `torch.load`). Extracting just
the teacher backbone's weights once here means
train_zone_segmentation_head.py's existing `--backbone-checkpoint` flag
and loading code (a plain `torch.load` + `load_state_dict`) work
unmodified against the result -- no need to special-case DCP loading
there.

Uses the teacher network, not the student: standard DINO-family practice
-- the teacher is the EMA-averaged, more stable network, consistently
the one used for downstream transfer in DINO/DINOv2/DINOv3's own
examples. Confirmed `SSLMetaArch.teacher` is an `nn.ModuleDict` with a
"backbone" key (`self.teacher = nn.ModuleDict(teacher_model_dict)`,
dinov3/train/ssl_meta_arch.py) -- same structure
`checkpointer.init_fsdp_model_from_checkpoint` relies on
(`model["backbone"].load_state_dict(...)`), so this isn't a guess.

Needs a GPU + the same distributed job setup train.py itself uses
(`setup_job`/`distributed.enable`) -- not runnable on the login node or
without SLURM. Run via submit_consolidate.sh.
"""
import argparse
import math
import sys

DINOV3_ROOT = "/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3"
sys.path.insert(0, DINOV3_ROOT)
sys.path.insert(0, DINOV3_ROOT + "/dinov3/train")

import torch  # noqa: E402

from dinov3.configs import setup_config, setup_job  # noqa: E402
from dinov3.checkpointer.checkpointer import load_checkpoint  # noqa: E402
from dinov3.train.ssl_meta_arch import SSLMetaArch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file",
                     default="/home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS/configs/dinov3_microus_ssl.yaml")
    ap.add_argument("--ckpt-dir",
                     default="/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3/local_dino/ckpt/29999",
                     help="the sharded DCP checkpoint directory to consolidate (the FINAL one, 29999, unless resuming an interrupted run)")
    ap.add_argument("--out",
                     default="/home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS/outputs/microus_ssl_backbone.pth")
    args = ap.parse_args()

    class _Args:
        config_file = args.config_file
        output_dir = "/tmp/consolidate_ssl_checkpoint_logs"
        seed = 0
        opts = []
        # setup_config also reads these top-level keys from the yaml itself
        # (same pattern train.py uses); only config_file/opts matter here.

    setup_job(output_dir=_Args.output_dir, seed=_Args.seed)
    cfg = setup_config(_Args, strict_cfg=False)

    # Mirrors train.py's own construction sequence exactly (train.py:1087-1106)
    # -- SSLMetaArch isn't a plain nn.Module you can just .to("cuda"):
    # confirmed directly (job 7882991) that a bare `model.to("cuda")` after
    # construction raises `NotImplementedError: Cannot copy out of meta
    # tensor; no data!` -- some of its buffers (RoPE position embeddings)
    # are meta tensors by construction, independent of whether the
    # constructor call itself is wrapped in a `torch.device("meta")`
    # context. The real flow is: build on meta, prepare the (FSDP)
    # distributed structure, THEN materialize with a sentinel-fill _apply
    # (not .to()), THEN load real weights into the now-real storage.
    with torch.device("meta"):
        model = SSLMetaArch(cfg)
    model.prepare_for_distributed_training()
    model._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan if t.dtype.is_floating_point else (2 ** (t.dtype.itemsize * 8 - 1)),
            device="cuda",
        ),
        recurse=True,
    )
    print("SSLMetaArch constructed and materialized on cuda, loading checkpoint...", flush=True)

    load_checkpoint(ckpt_dir=args.ckpt_dir, model=model, strict_loading=False)
    print(f"loaded checkpoint from {args.ckpt_dir}", flush=True)

    teacher_backbone_state = model.teacher["backbone"].state_dict()
    print(f"extracted teacher backbone state_dict, {len(teacher_backbone_state)} keys", flush=True)

    # Under FSDP, .state_dict() returns DTensor-wrapped parameters, not
    # plain tensors -- confirmed directly (first consolidation attempt,
    # job 7883079: saved fine, but loading it back required
    # weights_only=False and showed `cls_token` as a DTensor). A DTensor
    # needs its distributed/mesh context to deserialize and isn't what
    # train_zone_segmentation_head.py's plain `load_state_dict` expects.
    # world_size=1 here, so each DTensor's single local shard already IS
    # the whole tensor -- .full_tensor() (the general, correct way to
    # materialize a DTensor regardless of sharding/world size) converts
    # it to a plain CPU tensor.
    from torch.distributed.tensor import DTensor
    plain_state = {
        k: (v.full_tensor().cpu() if isinstance(v, DTensor) else v.cpu())
        for k, v in teacher_backbone_state.items()
    }
    torch.save(plain_state, args.out)
    print(f"saved consolidated backbone (plain tensors) to {args.out}", flush=True)


if __name__ == "__main__":
    main()

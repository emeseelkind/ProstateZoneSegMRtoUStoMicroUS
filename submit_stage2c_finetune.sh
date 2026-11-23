#!/bin/bash
# Stage 2(c): fine-tune the zone-segmentation head on Stage 2(a)'s
# propagated-label dataset (outputs/us_slices_dataset/, 3,609 slices).
# NOT runnable from the Claude Code session that wrote this -- same
# GPU/SLURM blocker as Stage 2(b). Submit yourself:
#
#   cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS
#   sbatch submit_stage2c_finetune.sh
#
# Can run independently of Stage 2(b) finishing -- defaults to the
# generic (non-domain-adapted) DINOv3 checkpoint. Once Stage 2(b)
# produces its own checkpoint, re-run with
# `--backbone-checkpoint <that checkpoint>` to compare, but READ this
# script's own module docstring first about the untested key-prefix
# assumption for loading an SSLMetaArch checkpoint here.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=zone_seg_finetune
#SBATCH --output=logs/stage2c_finetune-%j.log

# wandb already authenticated via ~/.netrc (confirmed), not hard-requiring
# WANDB_API_KEY as an env var -- `wandb login` first if that ever changes.

module load cuda/12.2
module load opencv/4.12.0
# `module load python/3.12` deliberately NOT loaded -- confirmed directly
# it wins the PATH race against `conda activate prozones` inside a
# non-interactive sbatch shell.

source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
# Still needed despite invoking python by absolute path below: this env's
# activate.d hook sets PYTHONNOUSERSITE=1, without which a leftover
# ~/.local torch install shadows prozones' own and fails to import
# (confirmed directly, smoke_test job 7861407: `libze_loader.so.1`
# missing from the `~/.local` torch 2.14.0+computecanada build).
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" train_zone_segmentation_head.py --device cuda

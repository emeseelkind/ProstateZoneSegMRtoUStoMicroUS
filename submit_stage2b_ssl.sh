#!/bin/bash
# Stage 2(b): continued DINOv3 SSL pretraining on unlabeled microUS.
# NOT runnable from the Claude Code session that wrote this -- SLURM
# client tools (squeue/sbatch) fail with a DNS SRV lookup error from that
# sandbox (checked repeatedly, not transient). Submit this yourself from
# a normal Killarney login shell:
#
#   cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS
#   sbatch submit_stage2b_ssl.sh
#
# Prerequisite: prepare_microus_ssl_dataset.py must have finished writing
# outputs/microus_ssl_pngs/ first (run separately, CPU-only, no SLURM
# needed -- check it's done with `ls outputs/microus_ssl_pngs | wc -l`,
# expect roughly 9,000 PNGs at the default --stride 5).

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --job-name=microus_ssl_prostatezones
#SBATCH --output=logs/stage2b_ssl-%j.log

export CHECKPOINT=/scratch/emese/prostatezones_ssl
export JOB_ID=$SLURM_JOB_ID
mkdir -p "$CHECKPOINT/$JOB_ID"
# wandb is already authenticated via ~/.netrc (confirmed: `wandb.Api()`
# resolves to entity 21ee17-queen-s-university without WANDB_API_KEY set)
# -- not hard-requiring the env var here anymore; export it yourself first
# if that ever stops being true (`wandb login`).

module load cuda/12.2
module load opencv/4.12.0
# `module load python/3.12` deliberately NOT loaded -- confirmed directly
# (smoke_test job 7861291) it wins the PATH race against
# `conda activate prozones` inside a non-interactive sbatch shell.

source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
# Still needed despite invoking python by absolute path below: this env's
# activate.d hook sets PYTHONNOUSERSITE=1, without which a leftover
# ~/.local torch install shadows prozones' own and fails to import
# (confirmed directly, smoke_test job 7861407: `libze_loader.so.1`
# missing from the `~/.local` torch 2.14.0+computecanada build).
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

DINOV3_ROOT=/home/emese/projects/aip-medilab/emese/medprojects/proside-dino-pca/dinov3
# dinov3/dinov3/train/train.py does bare `from monitor_ import ...` and
# `from debug_training import ...` -- not package-relative imports, so
# they only resolve if train.py's OWN directory is also directly on
# PYTHONPATH (confirmed directly, smoke_test job 7861631: ModuleNotFoundError
# for `monitor_` with only the repo root on PYTHONPATH).
export PYTHONPATH=$DINOV3_ROOT:$DINOV3_ROOT/dinov3/train:$PYTHONPATH

PROJECT_DIR=/home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS
cd "$DINOV3_ROOT"

srun "$PYTHON" -m dinov3.train.train --config-file "$PROJECT_DIR/configs/dinov3_microus_ssl.yaml"

#!/bin/bash
# Consolidates Stage 2(b)'s sharded DCP checkpoint into a plain
# backbone-only state_dict, so Stage 2(c) can load it with its existing
# --backbone-checkpoint flag unmodified. See consolidate_ssl_checkpoint.py
# for why this step is needed.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=consolidate_ssl_ckpt
#SBATCH --output=logs/consolidate-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs outputs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

# `srun` (not a bare invocation) is required -- dinov3's distributed setup
# (TorchDistributedEnvironment) reads SLURM_NTASKS/SLURM_PROCID etc. from
# the environment, which SLURM only populates for processes launched via
# srun within the job's allocation (confirmed: job 7882908 failed with
# `KeyError: 'SLURM_NTASKS'` without it -- both real training submit
# scripts already use srun for this exact reason, this one just missed it).
srun "$PYTHON" consolidate_ssl_checkpoint.py

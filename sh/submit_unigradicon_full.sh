#!/bin/bash
# US-multiGradICON reproduction (Track A), full finetuning run: 300 epochs,
# matching the paper's reported best prostate config (pretrained
# multiGradICON, LNCC^2, lambda=1.5, Dice weight 1, batch 1, lr 5e-5) --
# see unigradicon_muregpro/configs/full_finetune.yaml. Walltime is a guess
# (12h, same as this project's own Stage 2(b) SSL job) since per-iteration
# cost for multiGradICON's multi-resolution U-Net cascade at 175^3 hasn't
# been measured yet -- checkpointing (save_period: 50) makes this resumable
# if 12h isn't enough. Only submit after submit_unigradicon_smoke.sh has
# passed cleanly.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=unigradicon_full_finetune
#SBATCH --output=logs/unigradicon_full-%j.log

module load cuda/12.6
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate unigradicon
export PYTHONNOUSERSITE=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
UNIGRADICON_FINETUNE=/home/emese/miniconda3/envs/unigradicon/bin/unigradicon-finetune

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS/unigradicon_muregpro

srun "$UNIGRADICON_FINETUNE" --config configs/full_finetune.yaml

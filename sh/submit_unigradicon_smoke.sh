#!/bin/bash
# US-multiGradICON reproduction (Track A, Global_to_Local_Registration_Gabi.pdf),
# smoke test: 2-epoch real finetuning run (real mu-RegPro data, real
# pretrained multiGradICON checkpoint, real forward+backward+checkpoint
# save) on a real GPU, following this project's own established practice
# (Stage 2(b)/(c)) of never committing to a multi-hour job on CPU-only
# checks alone. Separate conda env (`unigradicon`, not `prozones`) so this
# doesn't risk the carefully-pinned torch 2.7.0+cu126 build dinov3 needs.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=unigradicon_smoke
#SBATCH --output=logs/unigradicon_smoke-%j.log

module load cuda/12.6
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate unigradicon
export PYTHONNOUSERSITE=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1  # this cluster's sitk/ITK segfaults at default thread count (confirmed on the login node)
UNIGRADICON_FINETUNE=/home/emese/miniconda3/envs/unigradicon/bin/unigradicon-finetune

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS/unigradicon_muregpro

srun "$UNIGRADICON_FINETUNE" --config configs/smoke_finetune.yaml

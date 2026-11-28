#!/bin/bash
# Re-runs Stage 2(c) on the row-axis-sliced dataset
# (outputs/us_slices_dataset_rowaxis/, 4,861 slices -- rectangular
# 227x360px crops, aspect 1.59, much closer to OPTIMUM/ExactVu's real
# linear-probe FOV aspect (1.65) than the original frame-axis dataset's
# square 360x360 crops) instead of the original outputs/us_slices_dataset/.
# Separate checkpoint dir and wandb project so it's directly comparable
# against the original (frame-axis) 0.4399 baseline without overwriting it.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=zone_seg_rowaxis
#SBATCH --output=logs/stage2c_rowaxis-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" train_zone_segmentation_head.py --device cuda \
    --dataset-dir outputs/us_slices_dataset_rowaxis \
    --checkpoint-dir outputs/zone_seg_checkpoints_rowaxis \
    --wandb-project prostatezones-zone-segmentation-rowaxis

#!/bin/bash
# 5-fold cross-validation of Stage 2(c) on the row-axis dataset (this
# project's current best single-split setup, best mean val Dice 0.4260).
# Each array task trains one fold in parallel; see aggregate_cv_results.py
# for combining the 5 fold_result.json outputs afterward.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --job-name=zone_seg_cv
#SBATCH --output=logs/stage2c_cv-%A_%a.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" train_zone_segmentation_head.py --device cuda \
    --dataset-dir outputs/us_slices_dataset_rowaxis \
    --n-folds 5 --fold "$SLURM_ARRAY_TASK_ID" \
    --checkpoint-dir "outputs/zone_seg_checkpoints_cv_fold${SLURM_ARRAY_TASK_ID}" \
    --wandb-project "prostatezones-zone-segmentation-cv"

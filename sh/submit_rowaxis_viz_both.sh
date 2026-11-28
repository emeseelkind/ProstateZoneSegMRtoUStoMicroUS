#!/bin/bash
#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=rowaxis_viz_both
#SBATCH --output=logs/rowaxis_viz_both-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

echo "=== held-out TRUS validation, row-axis checkpoint ==="
srun "$PYTHON" visualize_predictions.py \
    --dataset-dir outputs/us_slices_dataset_rowaxis \
    --checkpoint outputs/zone_seg_checkpoints_rowaxis/best.pth \
    --out-dir outputs/prediction_viz_rowaxis \
    --n-examples 6

echo "=== real UA linear microUS, row-axis checkpoint ==="
srun "$PYTHON" run_stage3_optimum_inference.py \
    --checkpoint outputs/zone_seg_checkpoints_rowaxis/best.pth \
    --out-dir outputs/stage3_optimum_viz_rowaxis \
    --n-cases 8

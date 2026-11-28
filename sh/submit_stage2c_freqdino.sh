#!/bin/bash
# FreqDINO-decoder variant of Stage 2(c), on the row-axis dataset (this
# project's current best single-split setup), for direct comparison
# against the existing baselines (row-axis 0.4260, frame-axis 0.4399,
# domain-adapted-backbone 0.4136).

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=zone_seg_freqdino
#SBATCH --output=logs/stage2c_freqdino-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" train_zone_segmentation_freqdino.py --device cuda \
    --dataset-dir outputs/us_slices_dataset_rowaxis \
    --checkpoint-dir outputs/zone_seg_checkpoints_freqdino \
    --wandb-project prostatezones-zone-segmentation-freqdino

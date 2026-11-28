#!/bin/bash
# Stacks the two independently-validated wins: the row-axis-retrained
# checkpoint (outputs/zone_seg_checkpoints_rowaxis/best.pth, matches
# training FOV aspect to the real linear probe) + resolution-matching
# at inference time (degrades the real UA frame's resolution toward the
# 6.5MHz training domain, see resolution_match.py) -- previously only
# tested separately, each against the ORIGINAL frame-axis checkpoint.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=stage3_rowaxis_resmatch
#SBATCH --output=logs/stage3_rowaxis_resmatch-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" run_stage3_resolution_match_compare.py \
    --checkpoint outputs/zone_seg_checkpoints_rowaxis/best.pth \
    --out-dir outputs/stage3_rowaxis_resmatch_viz \
    --n-cases 8

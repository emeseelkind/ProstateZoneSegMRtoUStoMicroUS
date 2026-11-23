#!/bin/bash
#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=stage3_res_match
#SBATCH --output=logs/stage3_res_match-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" run_stage3_resolution_match_compare.py --checkpoint outputs/zone_seg_checkpoints/best.pth --n-cases 8

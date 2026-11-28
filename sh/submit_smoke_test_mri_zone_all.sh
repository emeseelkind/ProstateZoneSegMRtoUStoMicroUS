#!/bin/bash
#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=smoke_mri_zone_all
#SBATCH --output=logs/smoke_mri_zone_all-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" run_zone_model.py Prostate-MRI-US-Biopsy-0037 \
    --mr-series 1.3.6.1.4.1.14519.5.2.1.258957370391712932603360851203111098567 \
    --device cuda --out-dir outputs/all_mri_zone_labels

srun "$PYTHON" run_zone_model.py Prostate-MRI-US-Biopsy-0042 \
    --mr-series 1.3.6.1.4.1.14519.5.2.1.187342053366628840125554171486352906314 \
    --device cuda --out-dir outputs/all_mri_zone_labels

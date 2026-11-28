#!/bin/bash
# Full 842-patient MRI zone-label run (no US pairing needed), GPU, sharded
# across a SLURM array. See run_zone_model_batch_all.py for the striping
# logic and resume behavior.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-19
#SBATCH --job-name=mri_zone_all
#SBATCH --output=logs/mri_zone_all-%A_%a.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" run_zone_model_batch_all.py --device cuda

#!/bin/bash
# Retry just the 59 patients that failed in job 7971896 with
# "RuntimeError: No CUDA GPUs are available" -- transient node/allocation
# flakiness, not a data problem (see run_zone_model_batch_all.py's
# resume-safe skip-if-exists logic: successful patients are untouched).

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --job-name=mri_zone_retry
#SBATCH --output=logs/mri_zone_retry-%A_%a.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

# Sanity check: fail loudly if this node has no GPU, instead of burning
# through all 59 patients with the same silent failure as job 7971896's
# task 16 did.
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'NO GPU ON THIS NODE'; print('GPU OK:', torch.cuda.get_device_name(0))"

srun "$PYTHON" run_zone_model_batch_all.py --device cuda \
    --patient-list outputs/all_mri_zone_labels/retry_patients.csv

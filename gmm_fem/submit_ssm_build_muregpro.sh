#!/bin/bash
# Track B: SSM build on mu-RegPro's own 65 train-case MR glands (fresh
# build, not reusing the TCIA ssm.npz) -- see ssm_build_muregpro.py.
# Moved from a login-node run to SLURM: the login-node run took 35+ min
# just to finish EM iteration 1/6 under heavy shared-node contention
# (load average 12-15 across 30 other users at the time), vs. 6.5 min for
# the whole 6-iteration TCIA job (120 patients) on a dedicated allocation.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=ssm_build_muregpro
#SBATCH --output=logs/ssm_build_muregpro-%j.log

source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONNOUSERSITE=1

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" -u gmm_fem/ssm_build_muregpro.py

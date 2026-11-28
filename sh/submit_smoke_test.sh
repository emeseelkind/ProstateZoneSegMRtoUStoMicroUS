#!/bin/bash
#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=stage2_smoke_test
#SBATCH --output=logs/smoke_test-%j.log

module load cuda/12.2
module load opencv/4.12.0
# `module load python/3.12` deliberately NOT loaded -- confirmed directly
# it wins the PATH race against `conda activate prozones` inside a
# non-interactive sbatch shell (CONDA_DEFAULT_ENV got set correctly, but
# `which python3` still resolved to the module's python).

source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
# Still needed even though we invoke python by absolute path below: this
# env's own activate.d hook sets PYTHONNOUSERSITE=1 (built that way
# earlier in this project specifically to stop a stale `~/.local`
# package from shadowing the env's own) -- found out the hard way just
# now that skipping `conda activate` entirely (first fix attempt, using
# only the absolute python path) loses that protection: a leftover
# `~/.local` torch 2.14.0+computecanada install shadowed prozones' own
# torch and failed to import (`libze_loader.so.1` missing). Both fixes
# are needed together: `conda activate` for its env-var side effects,
# absolute path for the actual invocation (PATH itself still isn't
# trustworthy here).
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS
"$PYTHON" -u smoke_test_stage2.py

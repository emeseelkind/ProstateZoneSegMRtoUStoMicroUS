#!/bin/bash
# Stage 2(c), domain-adapted backbone variant: same fine-tuning as
# submit_stage2c_finetune.sh, but starting from Stage 2(b)'s
# microUS-SSL-pretrained backbone (consolidated via
# consolidate_ssl_checkpoint.py into outputs/microus_ssl_backbone.pth)
# instead of the generic DINOv3 checkpoint. Separate checkpoint dir and
# wandb project from the generic-backbone run so both are directly
# comparable afterward -- this run's whole point is answering "does
# domain-adaptive SSL pretraining actually help," which needs the
# generic-backbone baseline (best mean val Dice 0.4399) intact to compare
# against, not overwritten.

#SBATCH --account=aip-medilab
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=zone_seg_finetune_domain_adapted
#SBATCH --output=logs/stage2c_domain_adapted-%j.log

module load cuda/12.2
module load opencv/4.12.0
source /home/emese/miniconda3/etc/profile.d/conda.sh
conda activate prozones
PYTHON=/home/emese/miniconda3/envs/prozones/bin/python3

mkdir -p logs
cd /home/emese/projects/aip-medilab/emese/ProstateZonesMRItoUStomicroUS

srun "$PYTHON" train_zone_segmentation_head.py --device cuda \
    --backbone-checkpoint outputs/microus_ssl_backbone.pth \
    --checkpoint-dir outputs/zone_seg_checkpoints_domain_adapted \
    --wandb-project prostatezones-zone-segmentation-domain-adapted

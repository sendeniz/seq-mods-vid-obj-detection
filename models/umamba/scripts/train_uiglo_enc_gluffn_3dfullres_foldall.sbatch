#!/bin/bash
#SBATCH --job-name=uiglo-enc-gluffn-3dfullres-foldall
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Same as train_uiglo_enc_3dfullres_foldall.sbatch, but glu_ffn=True at every
# IGLOLayer3D stage, matching the 2D best config's recipe. Total params:
# 45,847,066 (glu_ffn=False version: 43,503,494, +2.3M).
#
# Pinned to g016 for the same reason as the plain UIgloEnc job: stage 0 runs
# at full resolution on an 11GB card OOMs at this dataset's batch_size=2.

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection

export nnUNet_raw=/home/denis93/seq-mods-vid-obj-detection/data
export nnUNet_preprocessed=/home/denis93/seq-mods-vid-obj-detection/data/nnUNet_preprocessed
export nnUNet_results=/home/denis93/seq-mods-vid-obj-detection/data/nnUNet_results

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUIgloEncGLUFFN --c

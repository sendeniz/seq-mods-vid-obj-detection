#!/bin/bash
#SBATCH --job-name=umamba-enc-ss3d-separatecore-3dfullres-foldall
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

# Same as train_umamba_enc_ss3d_3dfullres_foldall.sbatch, but each of the 6
# scan directions gets its own SSM core (ss3d_core='separate') instead of one
# shared Mamba module -- matches how VMamba/Mamba-YOLO/SegMamba actually do
# multi-direction scanning. Total params: 52,954,758 (shared-core version:
# 43,218,758, +9.7M).
#
# Pinned to g016 for the same reason as the shared-core job: stage 0 runs at
# full resolution on an 11GB card OOMs at this dataset's batch_size=2.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUMambaEncSS3DSeparateCore --c

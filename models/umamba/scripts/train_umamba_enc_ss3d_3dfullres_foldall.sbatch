#!/bin/bash
#SBATCH --job-name=umamba-enc-ss3d-3dfullres-foldall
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

# Trains UMambaEncSS3D (3D, fold "all") on FLARE22/Dataset701_AbdomenCT -- same
# encoder/decoder structure as plain UMambaEnc, with MambaLayer swapped for
# MambaLayerSS3D at every one of the 6 encoder stages (not just the bottleneck;
# see models/umamba/umamba/nnunetv2/nets/UMambaEncSS3D_3d.py). Serial
# full-replacement after each stage, matching U-Mamba's own Enc discipline.
# ss3d_layers total: 1,949,440 params (vs. plain UMambaEnc's mamba_layers:
# 1,573,480 -- the latter's deepest stage uses channel-token mode at dim=210,
# ours stays spatial-grid at dim=320 throughout, hence the small difference).
#
# Pinned to g016 (the cluster's only H100, 80GB) on purpose: applying the
# 6-scan operator at stage 0 (full resolution, ~1.72M-token sequence) OOM'd
# during a batch=1 correctness check on an 11GB RTX 2080 Ti, but ran clean
# on the H100. This dataset's actual training batch_size is 2, so don't
# relax this pin to "any scavenger GPU" without re-testing on a bigger card.
#
# Compare its eval numbers (once run through predict_eval_umamba_bot_flare_val.sbatch
# with -tr nnUNetTrainerUMambaEncSS3D) against plain UMambaEnc and UIgloEnc.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUMambaEncSS3D --c

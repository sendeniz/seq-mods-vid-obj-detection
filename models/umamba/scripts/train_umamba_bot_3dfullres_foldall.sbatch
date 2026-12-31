#!/bin/bash
#SBATCH --job-name=umamba-bot-3dfullres-foldall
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

# Trains U-Mamba_Bot (3D, fold "all") on FLARE22/Dataset701_AbdomenCT, following the
# U-Mamba repo's own published command exactly (README.md "Train 3D U-Mamba_Bot model"),
# as a sanity-check replication of their reported numbers (DSC 0.8683 / NSD 0.9049,
# Table 3 of the paper) rather than our own protocol variant. fold "all" (not 5-fold CV)
# matches their README -- no held-out split from nnU-Net's own CV; scoring against the
# paper's number needs separate inference+evaluation against imagesVal/labelsVal later.
#
# AMP is left on (nnUNetTrainerUMambaBot's default, matching the README's exact command)
# even though the README's own "Remarks" section warns AMP can NaN the Mamba module --
# that warning is attached to UMambaEnc specifically (which has a NoAMP trainer provided
# upstream; no Bot equivalent exists). If this run NaNs, switch to a NoAMP variant next.
#
# Pinned to g016 (H100 x4, scavenger) per explicit request -- all 4 GPUs were already
# allocated when last checked, so this will likely sit PENDING in the queue until one
# frees up, rather than start immediately. batch_size/patch_size are unchanged from the
# original 8GB-memory-target plan (see nnUNetPlans.json) -- the H100 only buys faster
# wall-clock per iteration here, not a bigger batch/patch; changing either would deviate
# from the paper's own training recipe, which defeats the point of a sanity-check replication.
#
# Scavenger partition caps walltime at 3 days; nnU-Net's default is 1000 epochs/fold,
# which very likely won't fit in one submission. nnU-Net auto-saves checkpoint_latest.pth
# every epoch, so if this job hits the time limit or gets preempted, resubmit the same
# command with a trailing `--c` (continue from latest checkpoint) rather than restarting.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUMambaBot

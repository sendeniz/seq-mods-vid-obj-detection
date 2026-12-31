#!/bin/bash
#SBATCH --job-name=umamba-bot-ss3d-3dfullres-foldall
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Trains UMambaBotSS3D (3D, fold "all") on FLARE22/Dataset701_AbdomenCT -- same
# encoder/decoder as the plain UMambaBot replication (train_umamba_bot_3dfullres_foldall.sbatch),
# with MambaLayer swapped for MambaLayerSS3D (models/umamba/umamba/nnunetv2/nets/UMambaBotSS3D_3d.py):
# a 3D generalization of VMamba's SS2D cross-scan (what Mamba-YOLO's ODSSBlock uses).
# Uses MambaLayerSS3D's default scan='efficient' mode: 3 axis-orderings x 2 directions
# = 6 scans through ONE SHARED Mamba module, averaged back onto the grid -- following
# SegMamba/BiSegMamba's "tri-oriented" design. (scan='exhaustive' -- all 3!=6 axis
# permutations x 2 directions = 12 scans, the literal same-recipe extension of VMamba's
# own exhaustive-for-2D scheme -- is also implemented and cheap at this tiny bottleneck,
# but not used by default here; see the class docstring for the tradeoff.)
# Verified standalone before this run: param count identical to plain MambaLayer
# (675,840, zero added params), forward/backward clean, no NaN/Inf.
#
# This is the "fairer, non-strawman" Mamba baseline -- compare its eval numbers (once
# run through predict_eval_umamba_bot_flare_val.sbatch with -tr nnUNetTrainerUMambaBotSS3D)
# against both the plain UMambaBot replication (DSC 0.8623/NSD 0.8979) and IGLOLayer3D
# (once that's wired into its own UIgloBot variant) before drawing conclusions from
# either single-scan comparison alone.
#
# Pinned to g016 (H100, 80GB): an earlier run on scavenger landed on an 11GB
# RTX 2080 Ti, and the sibling UIgloBot job's decoder was already shown to be
# tight at this dataset's batch_size=2 on that card -- pinning to the H100
# avoids risking a multi-hour OOM crash on a smaller GPU. AMP left on, matching
# the plain Bot run's own settings, for an apples-to-apples comparison.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUMambaBotSS3D --c

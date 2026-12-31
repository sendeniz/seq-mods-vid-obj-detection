#!/bin/bash
#SBATCH --job-name=uiglo-enc-3dfullres-foldall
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

# Trains UIgloEnc (3D, fold "all") on FLARE22/Dataset701_AbdomenCT -- same
# encoder/decoder structure as plain UMambaEnc, with MambaLayer swapped for
# IGLOLayer3D at every one of the 6 encoder stages (not just the bottleneck;
# see models/umamba/umamba/nnunetv2/nets/UIgloEnc_3d.py). Serial
# full-replacement after each stage, matching U-Mamba's own Enc discipline.
# iglo_layers total: 2,234,176 params (vs. plain UMambaEnc's mamba_layers:
# 1,573,480, vs. UMambaEncSS3D's ss3d_layers: 1,949,440) -- per-stage ratio
# to MambaLayerSS3D is ~1.14x at every stage, same ratio as the Bot-level
# IGLOLayer3D vs. MambaLayer comparison.
#
# Pinned to g016 (the cluster's only H100, 80GB) for the same reason as
# train_umamba_enc_ss3d_3dfullres_foldall.sbatch: stage 0 runs at full
# resolution (~1.72M tokens) and this dataset's batch_size is 2 -- don't
# relax this pin to "any scavenger GPU" without re-testing on a bigger card.
#
# Compare its eval numbers (once run through predict_eval_umamba_bot_flare_val.sbatch
# with -tr nnUNetTrainerUIgloEnc) against plain UMambaEnc and UMambaEncSS3D.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUIgloEnc --c

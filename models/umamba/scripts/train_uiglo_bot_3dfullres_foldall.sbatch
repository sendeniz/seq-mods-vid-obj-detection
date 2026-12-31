#!/bin/bash
#SBATCH --job-name=uiglo-bot-3dfullres-foldall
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

# Trains UIgloBot (3D, fold "all") on FLARE22/Dataset701_AbdomenCT -- same
# encoder/decoder as the plain UMambaBot replication, with MambaLayer swapped for
# IGLOLayer3D (lives in the separate YOLOv9/IGLO repo tree, models/yolov9/models/
# hyena_model.py -- UIgloBot_3d.py adds it to sys.path at import time). IGLOLayer3D
# mirrors the real 2D best config's HyenaBlock recipe as closely as the bottleneck
# slot allows (bidirectional, concat fusion, local_skip, filter_order=16; no
# channel_mix_ffn, since the decoder's own convs already mix channels right after
# this slot, unlike the 2D backbone slot -- see IGLOLayer3D's docstring).
#
# Verified standalone and end-to-end before this run: iglo_layer alone has 770,816
# params (1.14x MambaLayer's 675,840 -- accepted as close enough, not exactly
# matched); the full UIgloBot network (42,040,134 params) builds correctly from the
# real plan (patch_size [40,224,192] -> bottleneck img_size (5,7,6), computed from
# pool_op_kernel_sizes in UIgloBot_3d.py's builder function), runs a full forward
# with all 5 deep-supervision heads at correct shapes, and backward is clean -- no
# NaN/Inf anywhere, every param gets a gradient.
#
# This and MambaLayerSS3D (train_umamba_bot_ss3d_3dfullres_foldall.sbatch, the
# 6-scan "fairer, non-strawman" Mamba baseline) are the two things to compare
# against the plain UMambaBot replication (DSC 0.8623/NSD 0.8979) once each is run
# through predict_eval_umamba_bot_flare_val.sbatch with the matching -tr flag.
#
# Pinned to g016 (H100, 80GB): an earlier end-to-end test already showed this
# network's decoder OOMing on an 11GB RTX 2080 Ti at this dataset's actual
# batch_size=2 (only passed after dropping to batch=1 for that test) -- pinning
# to the H100 avoids risking a multi-hour OOM crash mid-training. AMP left on,
# matching the plain Bot run's own settings, for an apples-to-apples comparison.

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

nnUNetv2_train 701 3d_fullres all -tr nnUNetTrainerUIgloBot --c

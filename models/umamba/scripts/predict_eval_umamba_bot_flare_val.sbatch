#!/bin/bash
#SBATCH --job-name=umamba-bot-predict-eval-flareval
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=0-02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Runs the real apples-to-apples replication check against the paper's reported
# U-Mamba_Bot number (DSC 0.8683 / NSD 0.9049, Table 3), which the fold-"all" training
# job's own logged "Mean Validation Dice" (0.9665) is NOT comparable to -- that number
# was nnU-Net re-predicting on the same 50 FLARE22_Tr_* training cases (fold "all" has
# no held-out split), not a genuine test-set score.
#
# data/Dataset701_AbdomenCT/imagesVal + labelsVal are the real held-out set: 50
# FLARETs_* cases from TCIA, annotated by the FLARE22 challenge organizers (confirmed
# via dataset.json's own description) -- disjoint from the 50 training cases. This is
# what the paper's own numbers were computed against.
#
# Uses the official U-Mamba README predict command (-f all -tr nnUNetTrainerUMambaBot
# --disable_tta), then scores predictions with the paper's own eval scripts
# (models/umamba/evaluation/abdomen_{DSC,NSD}_Eval.py), which require running from that
# directory (local `from SurfaceDice import ...`).
#
# First 3 attempts failed: (1) macOS AppleDouble junk files in imagesVal crashed the
# image reader (fixed by deleting them), (2)+(3) OOM at --mem=32G and then 64G even with
# -npp 1 -nps 1. Confirmed via header check (nibabel, no data load) that imagesVal
# genuinely contains some very large/thin-slice TCIA scans (FLARETs_0010: 782 slices,
# FLARETs_0015: 512, FLARETs_0050: 1338 slices at 1mm spacing) -- real, uncorrupted data,
# bigger than anything in the 50 training cases. BUT: the 64G run died ~17min in, well
# into the 50-case list (progress bars for many cases had already completed), not
# immediately on the first big case -- and reading resample_data_or_seg's code, the
# predict-time segmentation resize-back-to-original-resolution step always takes the
# cheap order_z=0 path (confirmed via the logged "order z is 0"), not the expensive
# per-class one-hot path. Both point to memory ACCUMULATING across cases in the
# preprocessing/export worker pipeline rather than any single case genuinely needing
# 64GB+. Rather than guess a much bigger --mem blindly, use nnUNetv2_predict's own
# -num_parts/-part_id mechanism to split the 50 cases into 5 independent process
# invocations (run sequentially below) -- each is a fresh Python process, so whatever
# was accumulating gets reset between parts. --mem=120G is a generous-but-reasoned
# safety margin for a single part (10 cases, including any of the large ones), not a
# blind guess, and comfortably fits on cheaper, less contended scavenger GPU nodes too
# (no longer need to force scheduling onto g016 specifically).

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

PRED_DIR=/home/denis93/seq-mods-vid-obj-detection/data/nnUNet_results/Dataset701_AbdomenCT/nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres/fold_all/predVal
mkdir -p "$PRED_DIR"

NUM_PARTS=5
for PART_ID in $(seq 0 $((NUM_PARTS - 1))); do
  echo "=== predicting part $PART_ID / $NUM_PARTS ==="
  nnUNetv2_predict \
    -i /home/denis93/seq-mods-vid-obj-detection/data/Dataset701_AbdomenCT/imagesVal \
    -o "$PRED_DIR" \
    -d 701 -c 3d_fullres -f all -tr nnUNetTrainerUMambaBot --disable_tta \
    -npp 1 -nps 1 -num_parts $NUM_PARTS -part_id $PART_ID
done

cd /home/denis93/seq-mods-vid-obj-detection/models/umamba/evaluation

python abdomen_DSC_Eval.py \
  --gt_path /home/denis93/seq-mods-vid-obj-detection/data/Dataset701_AbdomenCT/labelsVal \
  --seg_path "$PRED_DIR" \
  --save_path /home/denis93/seq-mods-vid-obj-detection/data/nnUNet_results/Dataset701_AbdomenCT/nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres/fold_all/predVal_DSC.csv

python abdomen_NSD_Eval.py \
  --gt_path /home/denis93/seq-mods-vid-obj-detection/data/Dataset701_AbdomenCT/labelsVal \
  --seg_path "$PRED_DIR" \
  --save_path /home/denis93/seq-mods-vid-obj-detection/data/nnUNet_results/Dataset701_AbdomenCT/nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres/fold_all/predVal_NSD.csv

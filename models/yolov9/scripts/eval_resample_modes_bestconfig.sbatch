#!/bin/bash
#SBATCH --job-name=eval-resample-modes-bestconfig
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --exclude=g013,g014,g015
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Same four-mode resample comparison as eval_resample_modes_gpu.sbatch / eval_resample_modes.sbatch, but on the
# current best-config checkpoint (gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-mambarecipe-
# 300ep-cocofull-amp-b64, epoch 299 -- the one in the full-COCO results table, IGLO-GELAN-T row) instead of the
# older hyena-hybrid-concat checkpoint those two scripts evaluated. Motivation: this best-config run's
# positional-grid resampling is bilinear by default (set_hyena_resample is never called in training/val), while
# the Wessels/HyenaNDv2 comparison row uses their own vendored SIRENKernelND, which extends its grid_cache
# analytically and never interpolates -- an uncontrolled confound sitting underneath the IGLO-vs-Wessels margin
# (+0.006 mAP@.5:.95), which is already below the project's ~0.0076 seed-noise threshold. This isolates how much
# of that margin (if any) is just resampling strategy rather than kernel design.
#   rect_bilinear    current behaviour (stored grid bilinearly resized, per-axis normalised coordinates)
#   rect_analytic    features recomputed on the actual grid, one isotropic coordinate pitch 1/(max(H,W)-1)
#   rect_fixedpitch  features recomputed on the actual grid with the BUILD-size pitch 1/(img_size-1): every pixel
#                    offset keeps its trained kernel weight -- this is Wessels et al.'s own scheme
#   square           all images letterboxed to 640x640 -> build size everywhere, no resampling (reference)
# The build-size path is bit-identical in all modes (unit-tested), so training and the trained weights are not
# affected; only off-build-size evaluation changes. Sanity check: rect_bilinear should reproduce results.csv's
# final-epoch (299) row to ~0.001 (mAP@.5:.95 0.4567, mAP@.5 0.6227). fp32 (half precision hits a cuFFT
# power-of-two limit), batch 32 (rect validation groups images into batches by aspect ratio, so batch size must
# stay fixed to be comparable across modes).
# Runs on `scavenger`, excluding only g013-g015 (2080 Ti nodes only have 20 CPUs total, 16 already taken by other
# jobs -- only 4 free, less than this job's --cpus-per-task=8, so the backfill scheduler queued there with a
# ~2.75h estimated start despite 2 free GPUs). g009-g012 (A5000, 24GB) had real slack for cpu+mem+gpu all at once
# when checked via scontrol (g012: 16 free CPUs, ~43GB free mem, 4/4 GPUs free). g016 (4x H100, 80GB each) is left
# eligible too -- its GPUs were all allocated at check time, but any that free up give the scheduler a fifth,
# higher-memory option; this model is small (~6M params) so plenty of VRAM headroom either way.
OUT=eval_resample_modes_bestconfig_results.txt
python scripts/eval_resample_modes.py \
    train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-mambarecipe-300ep-cocofull-amp-b64/weights/best.pt \
    ../../data/coco/coco.yaml --device 0 --batch 32 --workers 8 2>&1 | tee /dev/stderr | grep -E "RESULT|resample mode" >> $OUT
echo "--- results"
cat $OUT

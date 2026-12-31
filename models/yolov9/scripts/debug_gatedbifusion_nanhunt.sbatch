#!/bin/bash
#SBATCH --job-name=nanhunt-gatedbifusion
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Diagnostic run for the gated-bifusion NaN found in the real training run
# (gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-mambarecipe-300ep-cocofull-amp-b64,
# job 27094639): loss went NaN at epoch 0, batch 114/1849, and never recovered.
# HYENA_NAN_HUNT=1 instruments every HyenaBlock checkpoint (y_fwd/y_bwd post-fftconv2d,
# fuse_norm, fuse_gate/fuse_bi, out_proj, etc. -- see _nan_hunt_check in hyena_model.py) and
# raises at the FIRST non-finite tensor seen anywhere in the model, reporting exactly which
# checkpoint, plus a forced-fp32 replay of the same op on the same input to tell us whether
# it's a genuine NaN/Inf already in fp32, or an fp16-range overflow (|x| > 65504) that only
# appears once autocast casts it down.
#
# Working hypothesis (not yet confirmed) to check against the hunt's output: 'concat' always
# routes y_fwd/y_bwd through fuse_norm (LayerNorm) before they reach the block's output or any
# downstream fp16 op -- this strips their absolute scale regardless of how large they get.
# 'gated' instead combines the RAW y_fwd/y_bwd directly (y = gate*y_fwd + (1-gate)*y_bwd) --
# only the LayerNorm'd version feeds the gate itself, not the output. fftconv2d's own docstring
# already documents that y_fwd/y_bwd can be "legitimately large but finite in fp32 -- exceeding
# fp16's +-65504 range" for this kernel family. If that's what's happening, expect the hunt to
# fire at name="fuse_gate" (the combined y, not cat_feat/fuse_norm, since that one stays
# protected), with the fp32 replay coming back finite.
#
# Fresh run name/dir, deliberately NOT the poisoned gatedbifusion run's own dir -- this must
# start from scratch, never resume from a checkpoint already corrupted by the NaN.
# Expected to crash (RuntimeError) partway through epoch 0, not run to completion.
HYENA_NAN_HUNT=1 python -u train_backup.py \
  --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion.yaml \
  --data ../../data/coco/coco.yaml \
  --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
  --epochs 300 --batch-size 64 --imgsz 640 \
  --min-items 0 --close-mosaic 10 \
  --device 0 --workers 8 \
  --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-nanhunt-debug \
  --project train --exist-ok \
  --amp

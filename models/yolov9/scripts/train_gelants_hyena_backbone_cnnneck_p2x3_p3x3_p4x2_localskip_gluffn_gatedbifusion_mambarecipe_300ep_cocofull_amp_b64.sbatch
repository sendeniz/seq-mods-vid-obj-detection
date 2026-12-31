#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-gatedbifusion-fixed-amp-b64
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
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

# "Option B" (normalize AFTER combining): bi_fusion='gated', same model/recipe as our best
# config (6,046,643 params, 0.457 mAP@0.5:0.95, bi_fusion='concat') except the fwd/bwd kernel
# fusion rule. See gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion.yaml
# for the full design rationale.
#
# A first attempt at this (job 27094639) went permanently NaN at epoch 0 batch 114. Root-caused
# via HYENA_NAN_HUNT: 'concat' normalizes y_fwd/y_bwd BEFORE the learned fuse_bi projection, and
# 'add' normalizes the raw sum via post_fft_norm immediately AFTER combining (added after an
# earlier, separate real incident -- see that comment in hyena_model.py) -- but the original
# 'gated' combination used the raw y_fwd/y_bwd directly as the block's output with NO
# normalization at all. fftconv2d's own docstring already documents its output "can be
# legitimately large but finite in fp32 -- exceeding fp16's +-65504 range"; the nan hunt
# confirmed exactly that (out_proj, 8/26,214,400 non-finite values, fp32 replay of the same
# input/op came back fully finite). Fixed in hyena_model.py: bi_fusion='gated' now normalizes
# the gated combination immediately after computing it (gate_out_norm), same principle as
# post_fft_norm, applied to a gated sum instead of a plain one.
#
# Params: 6,047,443 -- +800 vs. the 'concat' baseline (gate_out_norm's LayerNorm, 2*C per block
# x 9 blocks), negligible (+0.013%). Re-verified after the fix: CPU forward+backward clean, 0/1311
# grad tensors with NaN/Inf.
#
# Running alongside bi_fusion='gated_prenorm' ("Option A": normalize each branch independently
# BEFORE combining -- see the sibling sbatch and gatedbifusion-prenorm.yaml) as a parallel,
# empirical A/B comparison of the two ways to fix the normalization gap, rather than deciding
# between them from theory alone.
#
# 24h time-boxed decision probe (not the full 72h ablation budget) -- speculative mechanism,
# not yet a confirmed paper candidate. If this shows a widening gap vs. best-config within 24h,
# cancel rather than let it run to completion -- do NOT escalate into FiLM or any other new
# mechanism regardless of how this lands (see conversation/project memory).
#
# Fresh run name/dir (...-gatedbifusion-fixed-...), deliberately NOT the original
# ...-gatedbifusion-... dir -- that one's last.pt/best.pt are poisoned by the pre-fix NaN run
# (job 27094639) and must never be resumed from.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-fixed-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-fixed-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

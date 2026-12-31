#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-gatedbifusion-prenorm-amp-b64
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

# "Option A" (normalize EACH BRANCH independently BEFORE combining): bi_fusion='gated_prenorm',
# same model/recipe as our best config (6,046,643 params, 0.457 mAP@0.5:0.95, bi_fusion='concat')
# except the fwd/bwd kernel fusion rule. See
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-prenorm.yaml
# for the full design rationale.
#
# Same gate (sigmoid, computed from the LayerNorm'd concat of fwd/bwd) as bi_fusion='gated',
# but the actual combination differs: each branch is normalized INDEPENDENTLY first
# (branch_norm_fwd, branch_norm_bwd), then the gate takes a convex combination of the two
# already-bounded, normalized branches. A convex combination (gate + (1-gate) = 1, both in
# [0,1]) of two bounded quantities is provably bounded by the larger of the two -- stronger than
# bi_fusion='gated' ("Option B", normalize AFTER combining instead -- see the sibling sbatch),
# at the cost of discarding each branch's raw relative magnitude before the gate ever uses it.
#
# Running alongside bi_fusion='gated' as a parallel, empirical A/B comparison of the two ways to
# combine the kernels, rather than deciding between them from theory alone -- see
# conversation/project memory for the full design discussion.
#
# Params: 6,048,243 -- +1600 vs. the 'concat' baseline (branch_norm_fwd + branch_norm_bwd, two
# LayerNorms per block x 9 blocks), negligible (+0.026%). CPU forward+backward smoke test clean,
# 0/1329 grad tensors with NaN/Inf.
#
# 24h time-boxed decision probe (not the full 72h ablation budget) -- speculative mechanism, not
# yet a confirmed paper candidate. If this shows a widening gap vs. best-config within 24h,
# cancel rather than let it run to completion -- do NOT escalate into FiLM or any other new
# mechanism regardless of how this lands (see conversation/project memory).
#
# Own run name/dir (...-gatedbifusion-prenorm-...) so this never touches or resumes any other
# run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-prenorm-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-prenorm.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gatedbifusion-prenorm-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

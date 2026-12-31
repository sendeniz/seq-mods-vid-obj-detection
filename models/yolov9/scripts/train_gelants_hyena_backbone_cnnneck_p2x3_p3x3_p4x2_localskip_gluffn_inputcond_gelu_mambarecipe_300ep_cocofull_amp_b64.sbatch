#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-inputcond-gelu-mambarecipe-amp-b64
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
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

# Pre-agreed fallback test for the mean+max input-conditioning experiment, not a new
# escalation. The sine-activation version
# (train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_localskip_gluffn_inputcond_mambarecipe_300ep_cocofull_amp_b64.sbatch)
# was cancelled early (~epoch 40-50/300): its mAP@0.5:0.95 gap vs. the localskip-gluffn
# baseline (~0.013) was 4-6x larger than the learnoffsetperchan run's own gap (~0.002-0.004)
# at the same relative point in training, and only weakly/decelerating-ly narrowing --
# extrapolated across the remaining epochs (training curves in this project consistently
# decelerate further, not accelerate) it was not plausibly going to close.
#
# This run is identical except kernel_activation='gelu' instead of 'sine' in every backbone
# block (see gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-gelu.yaml).
# Why: concatenation-conditioning underperforming on 'sine' doesn't by itself distinguish
# "input-conditioning doesn't help this architecture" from "concatenation is specifically a
# harder optimization target for periodic/SIREN activations" (the documented pi-GAN/Mehta
# risk that the sine run deliberately accepted as-is, exactly so this ambiguity could be
# resolved by this follow-up rather than guessed at). Same mean+max conditioning mechanism,
# same GAP+GMP context source, only the kernel generator's activation changes -- isolates
# that one variable.
#
# Decision rule (agreed in advance): if this GELU variant ALSO underperforms baseline (or
# the sine-conditioned run) by a similar or larger margin, conclude input-conditioning via
# this cheap, non-FiLM, concatenation-based mechanism is a bad approach for this
# architecture and drop the whole direction -- do NOT escalate into a FiLM-based mechanism
# next. FiLM would blur the "IGLO beats Wessels without their machinery" comparison that is
# the point of this architecture's design, and this entire input-conditioning side-quest is
# not on the critical path for the ICML submission (which prioritizes multi-seed COCO
# finalization and BTCV 3D over this exploratory extra).
#
# --time=24:00:00 (not the usual 72h cap) is deliberate: this is meant as a ~1-day probe to
# see whether GELU closes the gap meaningfully faster than sine did, not a full 300-epoch
# commitment. SLURM will stop it at the time limit if still running; results.csv and the
# checkpoint up to whatever epoch it reaches are preserved and resumable if worth continuing.
#
# Params: 6,071,955 (+25,312/+0.419% over the 6,046,643-param baseline) -- NOT quite
# identical to the sine-conditioned variant's 6,072,243: SineActivation carries a learnable
# per-unit frequency parameter that nn.GELU() doesn't have, so switching removes 9 backbone
# block instances (depth repeats 3+3+2+1) x 2 filters each (fwd+bwd) x filter_order=16 = 288
# params. Verified via real model instantiation.
#
# Own run name/dir (...-inputcond-gelu-...) so this never touches or resumes any other run's
# checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-gelu-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-gelu.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-gelu-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

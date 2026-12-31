#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-inputcond-mambarecipe-amp-b64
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

# Same model + same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as
# train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_localskip_gluffn_mambarecipe_300ep_cocofull_amp_b64.sbatch
# (our current best, 6,046,643 params, 0.457 mAP@0.5:0.95), EXCEPT the model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond.yaml -- every
# Hyena2DFilter in the backbone has use_input_conditioning=True: each HyenaBlock pools its
# own (pre-PE, pre-norm) conv input over the spatial dims with BOTH mean and max into a
# (B, 2*c1) context vector once per forward call, concatenated onto the position encoding
# fed into the kernel generator's FFN before its first Linear layer (the only widened
# layer). This makes the generated kernel vary per example in the batch instead of being
# shared across the whole batch like every other config in this project. mean+max, not mean
# alone: plain mean discards contrast/peak info (two feature maps with the same channel-wise
# mean but different spread/peak activation are indistinguishable to a mean-only context),
# and mean-only is a reachable special case of mean+max (the FFN's first layer can just learn
# to zero the max half) -- so mean+max is the strictly more informative experiment to run
# first, by the same containment-logic argument already used for learnable_offset_per_channel
# vs. a shared offset: a negative result here would imply mean-only would not have helped
# either. Deliberately NOT FiLM and NOT a transformer-style mechanism -- no scale/shift
# modulation of hidden activations, no class/register token, just plain global pooling of
# the conv feature map feeding into the same sine/SIREN kernel generator this project
# already uses everywhere else. kernel_activation is kept at 'sine', NOT swapped to GELU or
# anything else, even though pi-GAN (Chan et al., CVPR 2021) and Mehta et al. (ICCV 2021)
# both report concatenation-conditioning as a harder optimization target than FiLM
# specifically for periodic/SIREN activations -- changing the activation to dodge that
# documented risk would introduce an unrelated, unvalidated architecture change and confound
# this experiment, so we accept the risk as an honest, known limitation. A null result here
# is still informative about this mechanism on this architecture; if it loses, the
# GELU-conditioned variant is the natural follow-up, not attempted here.
# +25,600 params vs the localskip-gluffn baseline (6,072,243 vs 6,046,643, +0.423%),
# verified via real model instantiation (exactly 2x the +12,800/+0.212% delta of the
# mean-only variant this was upgraded from, since only context_dim doubled). Verified
# non-invasive: baseline model's own param count and behavior are byte-identical with
# use_input_conditioning left at its default (False) everywhere else. Verified via a CPU
# fp32 forward+backward smoke test (clean, no NaN grads, smart_optimizer picks up every
# trainable param with no special-casing needed) and a GPU AMP forward+backward smoke test
# at the real training resolution/batch (640x640, batch 4, fp16 autocast + GradScaler): 5/8
# steps skipped before settling at a stable loss scale of 2048, then 3 consecutive accepted
# steps with params staying finite throughout -- actually fewer skipped warm-up steps than
# both the unconditioned baseline and the mean-only variant needed (7/8, scale 512 for both),
# so this isn't a new instability, if anything it settles faster. No NaN/Inf ever reached
# the parameters.
# Own run name/dir (...-inputcond-...) so this never touches or resumes any other run's
# checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-inputcond-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

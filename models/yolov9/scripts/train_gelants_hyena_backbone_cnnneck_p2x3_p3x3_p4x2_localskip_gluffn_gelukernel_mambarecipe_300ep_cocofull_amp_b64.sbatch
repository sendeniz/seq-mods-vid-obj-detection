#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-gelukernel-mambarecipe-amp-b64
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
# (our current best, 6,046,643 params, 0.457 mAP@0.5:0.95), EXCEPT kernel_activation is
# 'gelu' instead of 'sine' in every backbone block -- no input-conditioning involved, this
# is a standalone ablation of the kernel generator's activation choice, independent of the
# (separately cancelled/fallback-tested) input-conditioning side-quest.
#
# Why: 'sine' (SIREN-style) has real theoretical motivation (SIREN, Sitzmann et al. 2020;
# Hyena, Poli et al. 2023 -- periodic activations avoid the spectral bias that biases
# ReLU/GELU MLPs toward smooth, low-frequency outputs, which matters for a kernel
# generator). But the only in-house test of this
# (gelan-s-hyena-full-simple-concat-gate-fusegate[-gelu], 100ep, COCO-small, an earlier/
# smaller architecture generation) found a near-tie (sine 0.34826 vs gelu 0.34744
# mAP@0.5:0.95 at epoch 99, a 0.0008 difference -- noise-level), not a decisive win for
# sine. This run re-tests the same question at the current best-config architecture and
# full 300-epoch/full-COCO scale, to settle whether the 'sine' choice is actually load-
# bearing for the paper's own design-choice justification or just inherited from the
# literature without a strong in-house empirical backing at this scale.
#
# Note: our SineActivation is NOT the traditional/Wessels-style SIREN activation -- see
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gelukernel.yaml's own
# header comment for the full detail (ours keeps a separate, directly-trainable per-unit
# frequency parameter; Wessels' omega_0 only sets a one-time init-time weight scale).
#
# Params: 6,046,355 (-288 vs the 6,046,643-param sine baseline, -0.0048%) -- SineActivation
# carries a learnable per-unit frequency parameter that nn.GELU() doesn't have (9 backbone
# block instances x 2 filters each (fwd+bwd) x filter_order=16 = 288). Verified via real
# model instantiation; CPU forward+backward smoke test clean, 0 NaN grads.
#
# Own run name/dir (...-gelukernel-...) so this never touches or resumes any other run's
# checkpoint; starts fresh. Full 72h/300-epoch budget (unlike the 24h input-conditioning
# GELU probe) since this is a real ablation candidate for the paper, not a quick fallback
# check.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gelukernel-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gelukernel.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-gelukernel-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

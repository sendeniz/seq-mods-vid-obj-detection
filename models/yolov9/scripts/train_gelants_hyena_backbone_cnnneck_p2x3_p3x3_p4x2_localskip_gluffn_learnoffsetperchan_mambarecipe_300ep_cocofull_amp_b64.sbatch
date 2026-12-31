#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-p4x2-localskip-gluffn-learnoffsetperchan-mambarecipe-amp-b64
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
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-learnoffsetperchan.yaml --
# every Hyena2DFilter has learnable_offset=True AND learnable_offset_per_channel=True: each
# channel gets its own learned (offset_i, offset_j) pair shifting where the decay envelope's
# self-tap sits, bounded via tanh(*0.5) so it can't leave the kernel's own represented grid,
# zero-init so training starts identical to the baseline (see that yaml's own header comment
# and Hyena2DFilter.__init__ in hyena_model.py for the full rationale). Per-channel, not the
# untested shared-offset variant, is the one being tested first: a shared scalar can only
# converge to a compromise/average direction across channels that may want to move in
# different directions, so per-channel is the strictly more informative test. Zero-init
# deliberately kept, not a structured init -- matches this project's own established pattern
# (decay_init='log_spaced' was only introduced AFTER a zero-init baseline was shown working,
# then calibrated from that run's own trained checkpoint spread); if this run shows a signal,
# a structured init informed by ITS trained offsets would be the natural follow-up, not a
# guess made now. Also note: the base model already has causal_kernel=False (centred grid,
# confirmed via direct instantiation), and max_offset=0.5 is the same half-span as that
# centred grid -- so this isn't just a decay tweak, it generalizes the old global, discrete
# causal-vs-centred choice into a continuous, per-channel-learned one, for free.
# +1,600 params vs the localskip-gluffn baseline (6,048,243 vs 6,046,643, +0.026%),
# verified via real model instantiation.
# Own run name/dir (...-learnoffsetperchan-...) so this never touches or resumes any
# other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-learnoffsetperchan-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-learnoffsetperchan.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-learnoffsetperchan-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

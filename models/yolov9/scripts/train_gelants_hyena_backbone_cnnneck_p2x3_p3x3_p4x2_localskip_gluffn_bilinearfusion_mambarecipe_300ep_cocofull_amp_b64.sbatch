#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-localskip-gluffn-bilinearfusion-amp-b64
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

# Same model + same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as our best
# config (train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_localskip_gluffn_mambarecipe_
# 300ep_cocofull_amp_b64.sbatch), EXCEPT the model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-bilinearfusion.yaml --
# every HyenaBlock's fwd/bwd fusion (bi_fusion) is switched from 'concat' to 'bilinear':
# concatenates [y_fwd, y_bwd, y_fwd*y_bwd] (adding the Hadamard product) before the same
# learned 1x1 projection, instead of just [y_fwd, y_bwd]. Follow-up to the closed, negative
# gated-bi_fusion ablation (MoE-style sigmoid gate -- see memory
# project_gatedbifusion_ablation_result.md): that gate is still an affine/convex
# combination of fwd and bwd, a strict superset of 'concat', and more affine expressivity
# there didn't help. 'bilinear' tests a genuinely different (multiplicative) primitive
# instead -- bilinear/outer-product pooling's diagonal (Lin et al. 2015, "Bilinear CNNs for
# Fine-Grained Visual Recognition"; Gao et al. 2016, "Compact Bilinear Pooling") over two
# independently-learned feature extractors (fwd, bwd) on the same spatial region, capturing
# joint fwd/bwd feature co-occurrence that no affine combination of them can express. The
# new fuse_bi_bilinear projection is zero-initialized (see HyenaBlock.__init__ in
# hyena_model.py), so training starts at the same identity/no-op point as 'concat's own
# first step would differ only by the (untrained) extra Hadamard channels -- it can only
# move away from identity if the mechanism earns its keep. Every other resolved HyenaBlock
# arg (n_kernels=2, local_skip=True, glu_ffn=True, hyena_residual='concat', ...) is
# byte-identical to the best config -- verified via a positional-arg-to-signature mapping
# script, not just by eye -- so bi_fusion is the only changed variable. +29,216 params vs
# best (6,075,859 vs 6,046,643, +0.48%) from widening the fuse projection/norm from 2*c1 to
# 3*c1 across the 4 backbone Hyena blocks.
# Own run name/dir (...-bilinearfusion-...) so this never touches or resumes any other
# run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-bilinearfusion-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-bilinearfusion.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-bilinearfusion-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi

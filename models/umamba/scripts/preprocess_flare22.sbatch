#!/bin/bash
#SBATCH --job-name=umamba-preprocess-flare22
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# CPU-only -- no --gres=gpu requested. nnU-Net's fingerprint extraction + preprocessing
# step (SimpleITK resampling over the 50 FLARE22 training volumes) is multiprocess but
# never touches the GPU. Running this on the shared login node directly fails with
# repeated "pthread_create(): Resource temporarily unavailable" even at -np 2 -- that
# node's thread/process budget is shared across every interactive user at once, and gets
# contended fast. A dedicated compute node has its own private budget, so this needs to
# run as a real job, not interactively.

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection

# Points nnU-Net at this repo's own data/ dir (sibling to data/coco, data/hyps), where
# Dataset701_AbdomenCT (FLARE22, pre-converted to nnU-Net format via U-Mamba's own
# packaged download) already lives. Relies on paths.py's restored env-var lookup --
# see models/umamba/umamba/nnunetv2/paths.py.
export nnUNet_raw=/home/denis93/seq-mods-vid-obj-detection/data
export nnUNet_preprocessed=/home/denis93/seq-mods-vid-obj-detection/data/nnUNet_preprocessed
export nnUNet_results=/home/denis93/seq-mods-vid-obj-detection/data/nnUNet_results

# Keep BLAS/OpenMP single-threaded -- preprocessing parallelizes at the case level
# (-npfp/-np below), not via intra-op matrix threading, and this avoids piling even more
# threads on top of the per-case worker processes.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

nnUNetv2_plan_and_preprocess -d 701 --verify_dataset_integrity -npfp 8 -np 8

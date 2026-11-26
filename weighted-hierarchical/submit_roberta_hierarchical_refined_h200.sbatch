#!/bin/bash --login
# Modified by Cursor: refined iter2 — 512, h0=5, h3a continue=4, r0/h3a loss weights.
#SBATCH --job-name=roberta-pan-hier-it2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=h200:1
#SBATCH --mem=40G
#SBATCH --time=04:00:00
# Keep at 4h — longer walltimes tend to hit the GPU-long queue.
#SBATCH --output=roberta_hier_iter2_%j.out
#SBATCH --error=roberta_hier_iter2_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module purge
module load Miniforge3/25.11.0-1
conda activate roberta-h200
export PYTHONNOUSERSITE=1
export HF_HOME="$SCRATCH/nlp_project/hf_cache"
export TOKENIZERS_PARALLELISM=false

python -u finetune_roberta_hierarchical_refined_h200.py \
    --data-dir pan25-generative-ai-detection-task2-train \
    --output-dir roberta_pan_task2_hierarchical_refined_iter2 \
    --batch-size 32 \
    --epochs 3 \
    --max-length 512 \
    --h0-mixed-weight 5.0 \
    --h3a-continue-weight 4.0 \
    --loss-weight-r0 1.25 \
    --loss-weight-h3a 1.5
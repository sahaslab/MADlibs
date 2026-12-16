#!/bin/bash
# Generate clips with YuE2 (conf/generator/yue2.yaml) for one prompt
# strategy, then run the MIR analysis on them. Submit from the repo root:
#
#   sbatch --job-name=generate_blank_yue2 experiments/generation/yue2.sh blank
#   sbatch experiments/generation/yue2.sh sdd generator.duration=30
#
# The first argument is the prompt strategy. Any further arguments are Hydra
# overrides, passed to both run_generation.py and run_mir.py.

# Name of the job (logs are named after it)
#SBATCH --job-name=generate_yue2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Account info
#SBATCH --account=sahaslab-gpu

# Number of compute nodes
#SBATCH --nodes=1

# One task with a few cores for file writing
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

# Request the GPU partition
#SBATCH --partition=h200

# Request one GPU
#SBATCH --gpus=1

# Walltime (job duration). On an H200 a 90 s clip takes about 35 s after a
# one-minute model load, so 12 h covers sdd (1,112 prompts, about 11 h). The
# strategies with 10,000 prompts need about 4 days, past the partition's 3-day
# limit, so they don't fit in one job.
#SBATCH --time=12:00:00

# Don't restart after preemption or a node failure. A restart starts over in a
# new run folder, and run_mir.py would analyze the partial one too.
#SBATCH --no-requeue

# Request CPU memory (the test jobs peaked at 10 GB)
#SBATCH --mem=64G

set -eo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: sbatch $0 <prompt_strategy> [hydra overrides...]" >&2
    exit 1
fi
strategy=$1
shift

args=(generator=yue2 prompt_strategy="$strategy" run.output_dir=MADLibs_output hydra.run.dir=/dartfs/rc/lab/S/SinghN/shared)

source /optnfs/common/miniconda3/etc/profile.d/conda.sh

cd /dartfs/rc/lab/S/SinghN/noah/imPROMPTu/madlibs

conda activate environment_yue2
python run_generation.py "${args[@]}" "$@"

conda deactivate
conda activate madlibs
python run_mir.py analysis_type=mir "${args[@]}" "$@"

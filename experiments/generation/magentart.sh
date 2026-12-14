#!/bin/bash
# Generate clips with MagentaRT (conf/generator/magentart.yaml) for one prompt
# strategy, then run the MIR analysis on them. Submit from the repo root:
#
#   sbatch --job-name=generate_blank_magentart experiments/generation/magentart.sh blank
#   sbatch experiments/generation/magentart.sh sdd generator.duration=30
#
# The first argument is the prompt strategy. Any further arguments are Hydra
# overrides, passed to both run_generation.py and run_mir.py.

# Name of the job (logs are named after it)
#SBATCH --job-name=generate_magentart
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Account info
#SBATCH --account=sahaslab-gpu

# Number of compute nodes
#SBATCH --nodes=1

# One task with a few cores for the text encoder and file writing
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

# Request the GPU partition
#SBATCH --partition=h200

# Request one GPU
#SBATCH --gpus=1

# Walltime (job duration). On an H200 a 10 s clip takes about 3 s blank and 5 s
# with a prompt, so 12 h covers blank (about 9 h) and sdd. The other strategies
# have 10,000 text prompts (about 15 h): submit those with --time=18:00:00.
#SBATCH --time=12:00:00

# Don't restart after preemption or a node failure. A restart starts over in a
# new run folder, and run_mir.py would analyze the partial one too.
#SBATCH --no-requeue

# Request CPU memory (the test jobs peaked at 13 GB)
#SBATCH --mem=64G

set -eo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: sbatch $0 <prompt_strategy> [hydra overrides...]" >&2
    exit 1
fi
strategy=$1
shift

args=(generator=magentart prompt_strategy="$strategy" run.output_dir=MADLibs_output hydra.run.dir=/dartfs/rc/lab/S/SinghN/shared)
# Blank prompts carry no text, so MagentaRT generates with its style input masked.
if [ "$strategy" = blank ]; then
    args+=(generator.use_prompt=false)
fi

source /optnfs/common/miniconda3/etc/profile.d/conda.sh

cd /dartfs/rc/lab/S/SinghN/noah/imPROMPTu/madlibs

conda activate environment_magentart
python run_generation.py "${args[@]}" "$@"

conda deactivate
conda activate madlibs
python run_mir.py analysis_type=mir "${args[@]}" "$@"

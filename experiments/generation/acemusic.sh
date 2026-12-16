#!/bin/bash
# Generate clips with ACE Music V1 Flash (conf/generator/acemusic.yaml) for one
# prompt strategy, then run the MIR analysis on them. Submit from the repo root:
#
#   sbatch --job-name=generate_blank_acemusic experiments/generation/acemusic.sh blank
#   sbatch experiments/generation/acemusic.sh sdd generator.params.duration=30
#
# The first argument is the prompt strategy. Any further arguments are Hydra
# overrides, passed to both run_generation.py and run_mir.py.

# Name of the job (logs are named after it)
#SBATCH --job-name=generate_acemusic
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Account info
#SBATCH --account=sahaslab-gpu

# Number of compute nodes
#SBATCH --nodes=1

# One task with a few cores for the two model workers and file writing
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

# Request the GPU partition
#SBATCH --partition=h200

# Request one GPU
#SBATCH --gpus=1

# Walltime (job duration). On an H200 the models take about 8 min to load and
# warm up, then a 90 s clip takes about 12 s, so 12 h covers sdd (1,112 prompts,
# about 4 h). The strategies with 10,000 prompts take about 33 h: submit those
# with --time=2-00:00:00.
#SBATCH --time=12:00:00

# Don't restart after preemption or a node failure. A restart starts over in a
# new run folder, and run_mir.py would analyze the partial one too.
#SBATCH --no-requeue

# Request CPU memory (the smoke run peaked at 16 GB)
#SBATCH --mem=64G

set -eo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: sbatch $0 <prompt_strategy> [hydra overrides...]" >&2
    exit 1
fi
strategy=$1
shift

args=(generator=acemusic prompt_strategy="$strategy" run.output_dir=MADLibs_output hydra.run.dir=/dartfs/rc/lab/S/SinghN/shared)

source /optnfs/common/miniconda3/etc/profile.d/conda.sh

cd /dartfs/rc/lab/S/SinghN/noah/imPROMPTu/madlibs

conda activate environment_acemusic
python run_generation.py "${args[@]}" "$@"

conda deactivate
conda activate madlibs
python run_mir.py analysis_type=mir "${args[@]}" "$@"

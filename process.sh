#!/bin/bash

#SBATCH -p WS-CPU2,GPU11Go
##SBATCH --exclude=cn60
##SBATCH -w cn52
#SBATCH --cpus-per-task 6
#SBATCH -J pro-uncer
#SBATCH --output=process_%j.out
#SBATCH --error=process_%j.err
##SBATCH --gres=gpu
##SBATCH --array=1-230 # Test with patients 3-4 first

# Execute the simulation with different patient CT images
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROCESS_SCRIPT="${PROCESS_SCRIPT:-$SCRIPT_DIR/combine_uncertainty200x2mm_energy.py}"
SINGULARITY_IMAGE="${SINGULARITY_IMAGE:-}"
CMD=(python "$PROCESS_SCRIPT")

if [ -n "$SINGULARITY_IMAGE" ]; then
    srun singularity exec --nv "$SINGULARITY_IMAGE" "${CMD[@]}"
else
    "${CMD[@]}"
fi

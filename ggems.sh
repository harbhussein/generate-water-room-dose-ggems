#!/bin/bash

#SBATCH -p GPU24Go
#SBATCH --exclude=cn35,cn40
##SBATCH -w cn52
#SBATCH --cpus-per-task 6
#SBATCH -J GGEMS1
#SBATCH --output=ggems_%a.out
#SBATCH --error=ggems_%a.err
#SBATCH --gres=gpu
#SBATCH --array=1-230%10 # Modify according to the number of patients

# Each SLURM job processes ONE patient without any angle variations
# Simple execution similar to ggems_original.sh but using SLURM array approach

# Get patient ID from SLURM array task ID
PATIENT_ID=$SLURM_ARRAY_TASK_ID
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_SCRIPT="${SIM_SCRIPT:-$SCRIPT_DIR/tech200x1cm_colorectal_liver_metastases.py}"
SINGULARITY_IMAGE="${SINGULARITY_IMAGE:-}"

# Create timestamp-based unique identifier
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
UNIQUE_ID="${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${TIMESTAMP}"

echo "================================"
echo "Job started at: $(date)"
echo "================================"
echo "SLURM Job ID: ${SLURM_JOB_ID}"
echo "SLURM Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Unique ID: ${UNIQUE_ID}"
echo ""
echo "Processing Patient ID: ${PATIENT_ID}"
echo ""
echo "Output file: logs/log_full_sim/${SLURM_ARRAY_TASK_ID}.out"
echo "Error file: logs/error_full_sim/${SLURM_ARRAY_TASK_ID}.err"
echo "================================"

# Execute the simulation with different patient CT images
CMD=(python "$SIM_SCRIPT" \
    -n 100000000 \
    --patient_id ${PATIENT_ID} \
    -e)

if [ -n "$SINGULARITY_IMAGE" ]; then
    singularity exec --nv "$SINGULARITY_IMAGE" "${CMD[@]}"
else
    "${CMD[@]}"
fi

echo ""
echo "================================"
echo "Simulation completed at: $(date)"
echo "Patient: ${PATIENT_ID}"
echo "================================"




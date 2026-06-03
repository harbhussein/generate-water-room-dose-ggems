#!/bin/bash

#SBATCH -p GPU48Go
#SBATCH --exclude=cn52,cn60
##SBATCH -w cn52
##SBATCH --cpus-per-task 6
#SBATCH -J Gmed3
#SBATCH --output=ggems_energy_%j.out
#SBATCH --error=ggems_energy_%j.err
#SBATCH --gres=gpu
#SBATCH --array=1-61

# Create timestamp-based unique identifier
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
UNIQUE_ID="${SLURM_JOB_ID}_${TIMESTAMP}"

# Get patient ID from SLURM array task ID
PATIENT_ID=$SLURM_ARRAY_TASK_ID
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_SCRIPT="${SIM_SCRIPT:-$SCRIPT_DIR/tech200x1cm_colorectal_liver_metastases.py}"
SINGULARITY_IMAGE="${SINGULARITY_IMAGE:-}"

# For each patient, run all 8 energies: 50, 60, 70, 80, 90, 100, 110, 120 keV
ENERGY_VALUES=(50 60 70 80 90 100 110 120)

echo "Job started at: $(date)"
echo "Unique ID: ${UNIQUE_ID}"
echo "Processing Patient ID: ${PATIENT_ID}"
echo "Running all 8 energies: ${ENERGY_VALUES[@]} keV"
echo "Output file: log_full_sim6/${UNIQUE_ID}.out"
echo "Error file: error_full_sim6/${UNIQUE_ID}.err"

# Loop through all 8 energies for this patient
for ENERGY in "${ENERGY_VALUES[@]}"; do
  echo "---"
  echo "Starting simulation for Patient ${PATIENT_ID} at Energy ${ENERGY} keV"
  echo "Time: $(date)"

  # Execute the simulation with different patient CT images
  CMD=(python "$SIM_SCRIPT" \
      -n 100000000 \
      --patient_id ${PATIENT_ID} \
      --energy ${ENERGY} \
      -e)

  if [ -n "$SINGULARITY_IMAGE" ]; then
      srun singularity exec --nv "$SINGULARITY_IMAGE" "${CMD[@]}"
  else
      "${CMD[@]}"
  fi
  
  echo "Completed simulation for Patient ${PATIENT_ID} at Energy ${ENERGY} keV"
  echo "Time: $(date)"
done

echo "All energies completed for Patient ${PATIENT_ID}" \




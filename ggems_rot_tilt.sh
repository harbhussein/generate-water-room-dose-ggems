#!/bin/bash

#SBATCH -p GPU48Go
#SBATCH --exclude=cn60,cn52
##SBATCH -w cn52
#SBATCH --cpus-per-task 6
#SBATCH -J GGEMS0
#SBATCH --output=ggems_rot_tilt_%a.out
#SBATCH --error=ggems_rot_tilt_%a.err
#SBATCH --gres=gpu
#SBATCH --array=1-40

# Each SLURM job processes ONE patient with all 169 angle combinations
# But each angle combination is spawned as a separate background process
# This allows multiple angle combinations to run in parallel if GPU resources available

# Define angle values
ANGLE_VALUES=(-30 -25 -20 -15 -10 -5 0 5 10 15 20 25 30)
#ANGLE_VALUES=(30 25 20 15 10 5 0 -5 -10 -15 -20 -25 -30)
#ANGLE_VALUES=(0 -5 5 -15 -10 -25 -30 25 10 15 20 25 30)
#ANGLE_VALUES=(0 -30)

NUM_ANGLES=${#ANGLE_VALUES[@]}  # 13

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
echo "SLURM Array Task ID: ${SLURM_ARRAY_TASK_ID} (Patient ${PATIENT_ID} out of 61)"
echo "Unique ID: ${UNIQUE_ID}"
echo ""
echo "Processing Patient ID: ${PATIENT_ID}"
echo "Total angle combinations to process: 169"
echo "Angles: ${ANGLE_VALUES[@]} degrees"
echo ""
echo "Output file: logs/log_full_rot1/${SLURM_ARRAY_TASK_ID}.out"
echo "Error file: logs/error_full_rot1/${SLURM_ARRAY_TASK_ID}.err"
echo "================================"

# Array to store background job PIDs
declare -a PIDS

# Maximum number of parallel processes (tune this based on available GPUs)
# Typical: 2-4 processes per GPU. Adjust MAX_PARALLEL to match your GPU count
MAX_PARALLEL=1

# Counter for active processes
ACTIVE_PROCESSES=0

# Loop through all combinations of rotation and tilting angles for this patient
# Each combination runs as a separate background process
# But we limit the number of parallel processes to avoid GPU memory overload
for ROT_X in "${ANGLE_VALUES[@]}"; do
  for ROT_Z in "${ANGLE_VALUES[@]}"; do
    
    # Wait if we have too many parallel processes
    while [ $(jobs -r | wc -l) -ge $MAX_PARALLEL ]; do
      sleep 5
    done
    
    echo "Spawning background process for Patient ${PATIENT_ID}: Tilting(X)=${ROT_X}° Rotation(Z)=${ROT_Z}° ($(jobs -r | wc -l) active)"
    
    # Execute the simulation in background
    # Each (patient, rot_x, rot_z) combination runs independently
    CMD=(python "$SIM_SCRIPT" \
        -n 100000000 \
        --patient_id ${PATIENT_ID} \
        --rot_x ${ROT_X} \
        --rot_z ${ROT_Z} \
        -e)

    if [ -n "$SINGULARITY_IMAGE" ]; then
        singularity exec --nv "$SINGULARITY_IMAGE" "${CMD[@]}" &
    else
        "${CMD[@]}" &
    fi
    
    # Store the background process PID
    PIDS+=($!)
    
    # Increment active process counter
    ((ACTIVE_PROCESSES++))
  done
done

echo ""
echo "All 169 angle combinations queued with MAX_PARALLEL=$MAX_PARALLEL"
echo "Now waiting for all processes to complete..."
echo ""

# Wait for all background processes to complete
for pid in "${PIDS[@]}"; do
  wait $pid
  if [ $? -eq 0 ]; then
    echo "Process $pid completed successfully"
  else
    echo "Process $pid failed with exit code $?"
  fi
done

echo ""
echo "================================"
echo "All simulations completed at: $(date)"
echo "Patient: ${PATIENT_ID}"
echo "Total angle combinations processed: 169"
echo "Output directory: output_rot/lungct_diagnosis/patient_${PATIENT_ID}_tiltX*_rotZ*/"
echo "================================"




#!/bin/bash
#SBATCH --job-name=ca_avg
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=ca_avg_%j.out
#SBATCH --error=ca_avg_%j.err

# --------------------------------------------------
# 1. Load required modules
# --------------------------------------------------
module load python/3.11.11-cuda
module load libffi/3.4.4

# --------------------------------------------------
# 2. Set working directory
# --------------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1

# --------------------------------------------------
# 3. Activate Python virtual environment
# --------------------------------------------------
source ~/projects/SpineResOUR/.venv_hpc/bin/activate

# --------------------------------------------------
# 4. Configure CPU threads
# --------------------------------------------------
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_DYNAMIC=FALSE

# --------------------------------------------------
# 5. Print job information
# --------------------------------------------------
echo "=========================================="
echo "Starting Attention avg visualization"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: 64 GB"
echo "Start time: $(date)"
echo "Python: $(python --version)"

# --------------------------------------------------
# 6. Verify Python dependencies
# --------------------------------------------------
python -c "
import torch
import numpy
import scipy
import nibabel
import matplotlib
import tqdm

print('All dependencies imported successfully')
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
"

if [ $? -ne 0 ]; then
    echo "ERROR: Python dependency verification failed."
    exit 1
fi

# --------------------------------------------------
# 7. Execute visualization script
# --------------------------------------------------
echo "=========================================="
echo "Running multi_visualizations2.py"
echo "=========================================="

python -u multi_visualizations2.py

EXIT_CODE=$?

# --------------------------------------------------
# 8. Report completion status
# --------------------------------------------------
echo "=========================================="

if [ $EXIT_CODE -eq 0 ]; then
    echo "Attention avg visualization completed successfully."
else
    echo "Attention avg visualization failed with exit code: $EXIT_CODE"
fi

echo "End time: $(date)"
echo "=========================================="

exit $EXIT_CODE

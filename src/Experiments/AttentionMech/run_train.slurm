#!/bin/bash

#SBATCH --job-name=spine_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=ynet_train_%j.out
#SBATCH --error=ynet_train_%j.err

set -euo pipefail

echo "=========================================="
echo "SPINE SEGMENTATION TRAINING"
echo "=========================================="

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

# Load modules
module load python/3.11.11-cuda
module load libffi/3.4.4
module load cuda/12.8

# Activate GPU environment
source ~/projects/SpineResOUR/.venv_gpu/bin/activate

# Move to training directory
cd ~/projects/SpineResOUR/src/Experiments/AttentionMech

echo "=========================================="
echo "GPU INFORMATION"
echo "=========================================="

nvidia-smi

echo "=========================================="
echo "PYTORCH INFORMATION"
echo "=========================================="

python -c "
import torch

print('PyTorch:', torch.__version__)
print('CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())

if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('GPU memory:', torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GB')
"

echo "=========================================="
echo "STARTING TRAINING"
echo "=========================================="

python -u multi_train.py

echo "=========================================="
echo "TRAINING FINISHED"
echo "End time: $(date)"
echo "=========================================="

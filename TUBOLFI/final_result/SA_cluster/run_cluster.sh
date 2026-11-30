#!/bin/bash -l
#SBATCH --chdir=/home/preto/TooManyAlternativesToHandle/TUBOLFI
#SBATCH --job-name=bolfi36
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=160GB
#SBATCH --time=08:00:00
#SBATCH --account=transpor
#SBATCH --output=/home/preto/TooManyAlternativesToHandle/TUBOLFI/output/slurm-%j.out

set -euo pipefail

module load gcc/13.2.0 python/3.11.7
source /home/preto/venvs/bolfi/bin/activate

export XLA_FLAGS="--xla_force_host_platform_device_count=${SLURM_CPUS_ON_NODE}"

# Threads = CPUs assigned to the job (#SBATCH --cpus-per-task above).
# BOLFI_NUM_THREADS is read by run_bolfi_canonical_v2.py as its num_threads; the Python script then
# sets OMP / MKL / NUMEXPR from it.
# Note: the kept results (result/SA) were made with 24 threads. A run with another number is valid,
# but its numbers will not match them digit for digit.
export BOLFI_NUM_THREADS=36
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=1 # maybe counld assign more for linux cluster; but not useful for windows, where it is set to 1 by default
export NUMEXPR_NUM_THREADS=1

export VECLIB_MAXIMUM_THREADS=1

echo "===== REPRODUCIBILITY ====="
date -u
git rev-parse HEAD
git status --short
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "CPUs: ${SLURM_CPUS_ON_NODE:-unknown}"
free -h
echo "==========================="

srun --cpu-bind=cores /usr/bin/time -v python -u run_bolfi_canonical_v2.py \
  --J 500 \
  --N 50000 \
  --P 10 \
  --simulator_type SA \
  --convergence_type fixed \
  --seed 42
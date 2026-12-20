#!/bin/bash
# One roofline job (scripts/roofline.py) on a Stokes CPU node or a Newton GPU node, labelled
# by its first argument (the file roofline_<label>.json): every CPU the job holds, the GPU
# when there is one, sizes from the second argument. Submitted by
# slurm/roofline_submit_all.sh.
LABEL=$1
SIZES=$2
cd "$HOME/Codes/helmsolve" || exit 1
trap 'timeout 300 rclone copy logs/slurm MyDropbox:helmsolve/logs/slurm --include "${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" --tpslimit 4 || echo "log upload failed"' EXIT
export HELMSOLVE_CPULIBS="$(cat logs/cpulibs)" HELMSOLVE_GPULIBS="$HOME/Codes/helmsolve_gpulibs"
PY="$HOME/.conda/envs/sips/bin/python"
echo "$LABEL on $(hostname), $SLURM_CPUS_PER_TASK CPUs, helmsolve at $(git log --oneline -1), $(date)"
lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; from helmsolve.solvers.cudss import _nvmath; _nvmath()" ||
    { echo "no GPU or no cuDSS"; exit 1; }
fi
OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" "$PY" -u scripts/roofline.py --host "$LABEL" \
  --cpu_threads "$SLURM_CPUS_PER_TASK" --sizes "$SIZES" --upload 1

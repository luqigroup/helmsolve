#!/bin/bash
# Setup of helmsolve on Stokes and Newton, which share one home. Nothing runs on a login node
# but sbatch, squeue and sacct (README section 7 of ~/Codes/new_repo), so the setup runs in a
# small Stokes CPU session. From Stokes's login node:
#   srun --account=asiahkoohi -p normal --cpus-per-task=4 --mem=8G --time=00:30:00 --job-name=helmsolve_setup bash -c '[ -d ~/Codes/helmsolve ] || git clone -q https://github.com/luqigroup/helmsolve.git ~/Codes/helmsolve; bash ~/Codes/helmsolve/slurm/cluster_setup.sh'
# It checks the clone out at TAG (the code the roofline jobs run) unless it is there already
# or a job may still read the clone: one queued here, or one that roofline_submit_all.sh
# recorded in logs/roofline_<label>.job, on either cluster, whose result is not on disk
# (README section 7 item 7; delete a job's file once it has failed). It installs the clone
# into sips with --no-deps, installs PARDISO
# (pydiso and MKL) under CPULIBS and cuDSS (nvmath-python) under GPULIBS when they are
# missing, both outside sips, checks the imports and rclone's MyDropbox remote, and runs the
# CPU tests and a tiny roofline. It ends with one line, ready or the error. Running it again
# is harmless.
set -uo pipefail
TAG=v0.3.0
REPO="$HOME/Codes/helmsolve"
CPULIBS="$HOME/Codes/helmsolve_cpulibs"
GPULIBS="$HOME/Codes/helmsolve_gpulibs"
PY="${PY:-$HOME/.conda/envs/sips/bin/python}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "FAIL  run this inside srun on a compute node, not on the login node"; exit 1; }
cd "$REPO" || exit 1
mkdir -p logs
rm -f logs/cluster_setup_done
git fetch -q --tags origin || { echo "FAIL  git fetch"; exit 1; }
busy=""
for f in logs/roofline_*.job; do
  [ -e "$f" ] || continue
  label=$(basename "$f" .job); label=${label#roofline_}
  compgen -G "data/checkpoints/roofline*/roofline_$label.json" > /dev/null || busy="$busy $label"
done
if squeue -h -u "$USER" -t PENDING,RUNNING -o "%j" | grep "^helmsolve_" | grep -vq "^helmsolve_setup$"; then
  busy="$busy (queued here)"
fi
if [ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")" ]; then
  :
elif [ -n "$busy" ]; then
  echo "FAIL  jobs may still read the clone ($busy): it is left at $(git log --oneline -1)"; exit 1
else
  git checkout -q --detach "$TAG" || { echo "FAIL  checkout $TAG"; exit 1; }
fi
[ -n "${HELMSOLVE_SETUP:-}" ] || HELMSOLVE_SETUP=1 exec bash "$0" "$@"   # run the tag's script
SITE="$CPULIBS/lib/python$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')/site-packages"
{
  echo "host=$(hostname)  $(git log --oneline -1)  $(date)"
  "$PY" -m pip install -q --no-deps -e "$REPO" || { echo "FAIL  pip install helmsolve"; exit 1; }
  if [ ! -d "$SITE/pydiso" ]; then
    "$PY" -m pip install -q --no-deps --ignore-installed --prefix "$CPULIBS" pydiso==0.3.1 \
      mkl==2026.3.0 intel-openmp==2026.3.0 tbb==2023.3.0 tcmlib==1.7.0 umf==1.3.0 \
      intel-cmplr-lib-ur==2026.3.0 || { echo "FAIL  pydiso"; exit 1; }
  fi
  if [ ! -d "$GPULIBS/nvmath" ]; then
    "$PY" -m pip install -q --no-deps --target "$GPULIBS" nvmath-python==1.1.0 \
      nvidia-cudss-cu12==1.0.0.35 "cuda-bindings>=12.9.2,<13" "cuda-core>=0.5,<2" \
      "cuda-pathfinder>=1.8.4,<2" || { echo "FAIL  nvmath"; exit 1; }
  fi
  (cd / && HELMSOLVE_CPULIBS="$SITE" "$PY" - "$REPO" <<'PYEOF') || { echo "FAIL  imports"; exit 1; }
import os, sys
import numpy, scipy, torch, projorg, helmsolve
assert os.path.realpath(helmsolve.__file__).startswith(os.path.realpath(sys.argv[1])), helmsolve.__file__
from helmsolve.solvers.pardiso import _pydiso
_pydiso()
print("torch", torch.__version__, "CUDA", torch.version.cuda, "helmsolve", helmsolve.__version__)
assert torch.version.cuda is None or torch.version.cuda.startswith("12"), "cuDSS 1.0 for CUDA 12"
PYEOF
  rclone listremotes | grep -q "^MyDropbox:$" || { echo "FAIL  no MyDropbox remote"; exit 1; }
  HELMSOLVE_CPULIBS="$SITE" OMP_NUM_THREADS=4 "$PY" -m pytest -q tests || { echo "FAIL  tests"; exit 1; }
  HELMSOLVE_CPULIBS="$SITE" "$PY" scripts/roofline.py --experiment_name roofline_smoke \
    --sizes 10 --cpu_threads 4 --gemm_n 256 --copy_mbytes 16 --repeat 1 --host smoke ||
    { echo "FAIL  tiny roofline"; exit 1; }
  echo "$SITE" > logs/cpulibs
  touch logs/cluster_setup_done
} > logs/cluster_setup.log 2>&1
if [ -f logs/cluster_setup_done ]; then
  echo "ready  helmsolve at $(git log --oneline -1) on $(hostname)"
else
  echo "FAIL  see $REPO/logs/cluster_setup.log:"; tail -n 15 logs/cluster_setup.log
fi

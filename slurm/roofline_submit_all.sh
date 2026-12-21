#!/bin/bash
# Submit the roofline job (slurm/roofline_task.sh) of the cluster this login node belongs to,
# after slurm/cluster_setup.sh has printed "ready" (Stokes and Newton share the home). It
# calls only squeue and sbatch. From each login node:
#   ssh stokes 'bash -lc "bash ~/Codes/helmsolve/slurm/roofline_submit_all.sh"'
#   ssh newton 'bash -lc "bash ~/Codes/helmsolve/slurm/roofline_submit_all.sh"'
# It submits nothing while the job is queued or running, or when its result is on disk, and
# writes the job ID to logs/roofline_<label>.job (cluster_setup.sh then leaves the checkout
# alone until the result is in). --dry-run prints the sbatch line. Defaults:
#   Stokes (login nodes euser*): one whole Sapphire Rapids node, 48 cores, 180 GB, two
#     hours, grids up to 96^3 plus the absorbing layers (about 1.4 million unknowns).
#   Newton (login nodes evuser*): one 16 GB V100 and its 16 CPUs (the small GPUs first,
#     README section 7 item 1), not on evc11 (its GPU is broken, README section 7), 90 GB,
#     one hour, grids up to 64^3.
set -euo pipefail
REPO="$HOME/Codes/helmsolve"
case "$(hostname -s)" in
  evuser*) CLUSTER=newton; LABEL=newton-v100; SIZES=24,32,40,48,56,64
           RES=(--gres=gpu:tesla_v100-pcie-16gb:1 --exclude=evc11 --cpus-per-task=16 --mem=90G
                --time=01:00:00) ;;
  euser*)  CLUSTER=stokes; LABEL=stokes-sapphirerapids; SIZES=24,32,40,48,64,80,96
           RES=(--exclusive --constraint=sapphirerapids --cpus-per-task=48 --mem=180G
                --time=02:00:00) ;;
  *) echo "run this on the Stokes or Newton login node (host $(hostname -s))"; exit 1 ;;
esac
NAME=helmsolve_roofline_$CLUSTER
[ -f "$REPO/logs/cluster_setup_done" ] || { echo "run slurm/cluster_setup.sh first"; exit 1; }
# without Slurm on the path an empty squeue would read as nothing queued
command -v squeue > /dev/null && command -v sbatch > /dev/null ||
  { echo "no squeue or sbatch here: run this from a login shell (bash -l)"; exit 1; }
if squeue -h -u "${USER:-$(id -un)}" -n "$NAME" -o "%i" | grep -q .; then
  echo "skip: $NAME is queued or running ($(squeue -h -u "${USER:-$(id -un)}" -n "$NAME" -o "%i" | head -1))"
  exit 0
fi
if compgen -G "$REPO/data/checkpoints/roofline*/roofline_$LABEL.json" > /dev/null; then
  echo "skip: roofline_$LABEL.json is on disk"; exit 0
fi
mkdir -p "$REPO/logs/slurm"
cmd=(sbatch --parsable --account=asiahkoohi -p normal --job-name="$NAME" --nodes=1 --ntasks=1
     "${RES[@]}" --output="$REPO/logs/slurm/%x_%j.log"
     "$REPO/slurm/roofline_task.sh" "$LABEL" "$SIZES")
if [ "${1:-}" = "--dry-run" ]; then echo "${cmd[*]}"; exit 0; fi
id=$("${cmd[@]}")
echo "$id" > "$REPO/logs/roofline_$LABEL.job"
echo "submitted $NAME: $id"

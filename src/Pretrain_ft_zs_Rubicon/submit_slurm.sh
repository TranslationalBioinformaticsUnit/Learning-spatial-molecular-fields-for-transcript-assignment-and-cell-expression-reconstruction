#!/usr/bin/env bash
# Submit any script of this folder as one Slurm job.
# Usage: bash submit_slurm.sh SCRIPT.sh args...
#   e.g. CPUS=32 MEM=128G SHARDS=8 JOBS=8 bash submit_slurm.sh segment.sh mysample 2
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script="${1:?script}"; shift
export RUBICON_WORKDIR="${RUBICON_WORKDIR:-$PWD}"
mkdir -p "$RUBICON_WORKDIR/logs"
sbatch --cpus-per-task="${CPUS:-4}" --mem="${MEM:-32G}" --time="${TIME:-24:00:00}" \
  --job-name="rubicon_${script%.sh}" --output="$RUBICON_WORKDIR/logs/%x_%j.log" --export=ALL \
  --wrap="bash $(printf '%q ' "$CODE/$script" "$@")"

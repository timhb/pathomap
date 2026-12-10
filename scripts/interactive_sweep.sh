#!/bin/bash
# Run a sweep manifest on the GPUs of an interactive allocation: one worker process per GPU.
#
#   scripts/interactive_sweep.sh MANIFEST [--reverse]
#
# Worker g of N takes array tasks g, g+N, g+2N, ... (descending with --reverse, e.g. to meet a batch
# array that works upward). Each worker is one `pathomap sweep run` process that loads the slide table
# once and reuses a pooled matrix across consecutive tasks of the same encoder/pooling. Runs that are
# already done are skipped, so this can run next to a batch array or another worker on the same or an
# overlapping manifest, and can be restarted after an interruption.
#
# Logs: logs/interactive_<manifest stem>_gpu<g>.log, one per worker. Run it inside tmux so that it
# survives a disconnect; the workers stop when the allocation ends.
set -euo pipefail
cd "$(dirname "$0")/.."

manifest=${1:?usage: scripts/interactive_sweep.sh MANIFEST [--reverse]}
order=${2:-}
[ -f "$manifest" ] || { echo "no such manifest: $manifest" >&2; exit 1; }

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
n=${#gpus[@]}
[ "$n" -gt 0 ] || { echo "no GPU visible" >&2; exit 1; }
last=$(tail -n +2 "$manifest" | cut -d, -f1 | sort -n | tail -1)
stem=$(basename "$manifest" .csv)
mkdir -p logs

echo "$manifest: array tasks 0-$last on $n GPU(s): ${gpus[*]}"
pids=()
for g in $(seq 0 $((n - 1))); do
  if [ "$order" = "--reverse" ]; then
    tasks=$(seq $((last - g)) -$n 0)
  else
    tasks=$(seq "$g" "$n" "$last")
  fi
  log=logs/interactive_${stem}_gpu${g}.log
  CUDA_VISIBLE_DEVICES=${gpus[$g]} uv run --no-sync pathomap sweep run "$manifest" --index $tasks --device "${DEVICE:-cuda}" \
    > "$log" 2>&1 &
  pids+=($!)
  echo "  worker $g on GPU ${gpus[$g]}: $(echo $tasks | wc -w) tasks, log $log (pid $!)"
done
echo "follow with:  tail -f logs/interactive_${stem}_gpu*.log"

status=0
for g in "${!pids[@]}"; do
  wait "${pids[$g]}" || { echo "worker $g exited with $?: see logs/interactive_${stem}_gpu${g}.log"; status=1; }
done
echo "all workers finished; progress: uv run pathomap collect --manifest $manifest"
exit $status

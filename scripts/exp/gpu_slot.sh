#!/usr/bin/env bash
# Reserve one GPU slot of the training queues for an evaluation (source this file).
#   source scripts/exp/gpu_slot.sh
#   gpu_slot_reserve EXP-0054 4500 [--claimed]   # reserve; [wait until a starting run claims it;] wait until
#                                                 # >= 4500 MiB are free (returns when usable)
#   ...GPU work...
#   gpu_slot_release EXP-0054          # also done automatically on exit (trap)
# The next training run that starts claims the reservation (scripts/train.py renames it to
# <name>.claimed-<exp_id>) and waits until it is released; other runs start normally, so exactly one slot is
# lent and running trainings are never interrupted.
_GPU_SLOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
gpu_free_mib() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $2-$1}'; }
gpu_slot_reserve() {   # gpu_slot_reserve NAME [NEED_MIB] [--claimed]
  local name="$1" need="${2:-4500}" mode="${3:-}" res="$_GPU_SLOT_ROOT/outputs/queue/reserve"
  mkdir -p "$res"
  ls "$res/$name" "$res/$name".claimed-* >/dev/null 2>&1 || touch "$res/$name"
  trap "gpu_slot_release '$name'" EXIT
  if [ "$mode" = "--claimed" ]; then   # only use a slot that a training has actually handed over
    echo "[gpu_slot] $(date -Is) reserved $name; waiting until a starting run claims it"
    until ls "$res/$name".claimed-* >/dev/null 2>&1; do sleep 30; done
  fi
  echo "[gpu_slot] $(date -Is) reserved $name; waiting for >= $need MiB free (now $(gpu_free_mib))"
  until [ "$(gpu_free_mib)" -ge "$need" ]; do sleep 60; done
  echo "[gpu_slot] $(date -Is) $name: $(gpu_free_mib) MiB free, claimed by: $(ls "$res" | grep "^$name.claimed-" | sed 's/.*claimed-//' || true)"
}
gpu_slot_release() {
  local name="$1" res="$_GPU_SLOT_ROOT/outputs/queue/reserve"
  rm -f "$res/$name" "$res/$name".claimed-* && echo "[gpu_slot] $(date -Is) released $name"
}

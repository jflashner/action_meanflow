#!/bin/bash
set -euo pipefail

mkdir -p results/final/logs

RUNS=(
  "wm_meanflow_ctxnoise Boxing"
  "wm_meanflow_ctxnoise Breakout"
  "wm_meanflow_selfforcing Boxing"
  "wm_meanflow_selfforcing Breakout"
  "wm_meanflow_sf_ctxnoise Boxing"
  "wm_meanflow_sf_ctxnoise Breakout"
)

NUM_GPUS=$(nvidia-smi -L | wc -l)
THREADS=$(( $(nproc) / NUM_GPUS ))
(( THREADS > 4 )) && THREADS=4
(( THREADS < 1 )) && THREADS=1

run_one() {
  local gpu_id=$1
  local exp=$2
  local game=$3
  local run_dir="runs/${exp}/${game}/seed1"

  if [[ -f "${run_dir}/.run_is_over" && -f "${run_dir}/checkpoints/agent_epoch_00100.pt" ]]; then
    echo "[GPU ${gpu_id}] Skipping ${exp} (${game}) - already at epoch 100."
    return 0
  fi

  # Remove old .run_is_over from epoch 31 so training can continue to 100
  rm -f "${run_dir}/.run_is_over"

  local resume_flag=""
  if ls "${run_dir}"/checkpoints/*.pt >/dev/null 2>&1; then
    resume_flag="common.resume=true"
    echo "[GPU ${gpu_id}] Resuming ${exp} (${game}) from latest checkpoint..."
  else
    echo "[GPU ${gpu_id}] Starting ${exp} (${game}) from scratch..."
  fi

  OMP_NUM_THREADS=${THREADS} CUDA_VISIBLE_DEVICES=${gpu_id} \
    ./m_flow/bin/python src/main.py \
    +experiment="${exp}" \
    env.train.id="${game}NoFrameskip-v4" \
    static_dataset.path="/home/noman/noman/research/action_meanflow/data/${game}" \
    common.devices=all \
    common.seed=1 \
    training.num_final_epochs=100 \
    wandb.mode=disabled \
    hydra.run.dir="${run_dir}" \
    ${resume_flag} \
    > "results/final/logs/${exp}_${game}_direct.log" 2>&1

  echo "[GPU ${gpu_id}] Finished ${exp} (${game})."
}

for (( i=0; i<${#RUNS[@]}; i+=NUM_GPUS )); do
  for (( g=0; g<NUM_GPUS && i+g<${#RUNS[@]}; g++ )); do
    read -r exp game <<< "${RUNS[i+g]}"
    run_one "$g" "$exp" "$game" &
  done
  wait
done

echo "All 6 Task 4 runs complete."

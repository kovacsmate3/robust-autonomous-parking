#!/usr/bin/env bash
# Train and evaluate PPO, SAC, SAC+HER, DDPG and DDPG+HER on configs/environment_obstacles.yaml,
# three seeds each (#49). Runs that already have a model are skipped, so rerun after a crash.
#
#   scripts/train_obstacles.sh          # CPU, JOBS runs at a time
#   scripts/train_obstacles.sh --gpu    # installs CUDA PyTorch; SAC and DDPG train on the GPU
#
# JOBS (default: cores / 2) runs train at once, each with THREADS (default: cores / JOBS) torch
# threads. PPO always trains on the CPU, where SB3 runs MLP policies faster. Each run's output
# goes to results/logs/<run>.log; the per-run summary is printed at the end. Every GPU process
# holds a few hundred MB of CUDA context, so keep JOBS around 6 on a 4 GB card.
# ONLY="sac-her ddpg-her" trains a subset; TIMESTEPS=150000 SUFFIX=-150k gives longer runs their
# own names (sac-her-obstacles-150k-seed0), so the 50k-step runs are kept. Unless TIMESTEPS is
# set, the PPO runs take PPO_TIMESTEPS (default 200000) steps: configs/ppo.yaml defaults to 3M
# steps on 8 environments since #53, which is many hours on this scene.
# CURRICULUM=configs/curriculum.yaml trains with fewer trees first, and
# ENV_CONFIG=configs/environment_obstacles_strict.yaml on the strict scene; give each its own SUFFIX.
# Smoke test: TIMESTEPS=600 EPISODES=2 RESULTS=/tmp/smoke scripts/train_obstacles.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export ENV_CONFIG=${ENV_CONFIG:-configs/environment_obstacles.yaml}
export RESULTS=${RESULTS:-results} TIMESTEPS=${TIMESTEPS:-} EPISODES=${EPISODES:-100}
export SUFFIX=${SUFFIX:-} CURRICULUM=${CURRICULUM:-} PPO_TIMESTEPS=${PPO_TIMESTEPS:-200000}
ONLY=${ONLY:-}
SEEDS=(0 1 2)
CORES=$(nproc)
export JOBS=${JOBS:-$(( CORES / 2 > 0 ? CORES / 2 : 1 ))}
export THREADS=${THREADS:-$(( CORES / JOBS > 0 ? CORES / JOBS : 1 ))}
# uv run would otherwise reinstall the locked CPU-only torch over the CUDA build.
export UV_NO_SYNC=1

if [[ ${1:-} == --gpu ]]; then
  # Leave torch and its CUDA libraries alone, so reruns don't swap the CPU build back in.
  uv sync --frozen --inexact --no-install-package torch
  if ! uv run python -c "import torch; assert torch.version.cuda" 2>/dev/null; then
    # The CUDA 12.6 build of the locked version still supports older GPUs such as the 1050 Ti.
    version=$(uv export --frozen --no-hashes | sed -n "s/^torch==\([0-9.]*\)+cpu.*/\1/p")
    uv pip install --reinstall-package torch "torch==$version" \
      --index-url https://download.pytorch.org/whl/cu126
  fi
  # get_arch_list() lacks sm_61, but its sm_60 kernels run on sm_61, so test with a real kernel.
  uv run python -c "
import torch
assert torch.cuda.is_available(), 'CUDA is not available'
x = torch.ones(64, 64, device='cuda')
torch.nn.functional.relu(x @ x).sum().item()
print('Training SAC and DDPG on', torch.cuda.get_device_name(), torch.cuda.get_arch_list())
"
else
  uv sync --frozen
fi

# run name, algorithm, algorithm config
RUNS=(
  "ppo ppo configs/ppo.yaml"
  "sac-her sac configs/sac.yaml"
  "sac-plain sac configs/sac_plain.yaml"
  "ddpg-her ddpg configs/ddpg.yaml"
  "ddpg-plain ddpg configs/ddpg_plain.yaml"
)

run() {
  local name=$1-obstacles$SUFFIX-seed$4 algo=$2 config=$3 seed=$4
  local run_dir=$RESULTS/models/$name log=$RESULTS/logs/$name.log
  if [[ -f $run_dir/model.zip ]]; then
    echo "skip  $name (already trained)"
  else
    echo "start $name"
    local timesteps=$TIMESTEPS
    if [[ $algo == ppo ]]; then
      # SB3 trains on the GPU whenever torch sees one, so hide it from PPO.
      export CUDA_VISIBLE_DEVICES=
      timesteps=${TIMESTEPS:-$PPO_TIMESTEPS}  # configs/ppo.yaml: 3M steps on 8 envs since #53
    fi
    OMP_NUM_THREADS=$THREADS uv run poe train --algo "$algo" \
      --seed "$seed" --algo-config "$config" --env-config "$ENV_CONFIG" --name "$name" \
      --results "$RESULTS" ${timesteps:+--timesteps "$timesteps"} \
      ${CURRICULUM:+--curriculum "$CURRICULUM"} > "$log" 2>&1 \
      || { echo "FAIL  $name, see $log"; return 1; }
  fi
  if [[ ! -f $run_dir/evaluation/summary.csv ]]; then
    OMP_NUM_THREADS=$THREADS uv run poe evaluate --run "$run_dir" --episodes "$EPISODES" \
      >> "$log" 2>&1 \
      || { echo "FAIL  $name evaluation, see $log"; return 1; }
  fi
  echo "done  $name"
}
export -f run

mkdir -p "$RESULTS/logs"
echo "$JOBS runs at a time, $THREADS threads each"
status=0
for seed in "${SEEDS[@]}"; do
  for spec in "${RUNS[@]}"; do
    if [[ -z $ONLY || " $ONLY " == *" ${spec%% *} "* ]]; then echo "$spec $seed"; fi
  done
done | xargs -P "$JOBS" -L 1 bash -c 'run "$@"' _ || status=$?

uv run python - "$RESULTS" <<'EOF'
import sys
from pathlib import Path

import pandas as pd

rows = [
    {"run": path.parents[1].name, **pd.read_csv(path).iloc[0]}
    for path in sorted(Path(sys.argv[1], "models").glob("*-obstacles*-seed*/evaluation/summary.csv"))
]
if rows:
    table = pd.DataFrame(rows)
    table.to_csv(Path(sys.argv[1], "obstacles_summary.csv"), index=False)
    print(table[["run", "success_rate", "collision_rate", "timeout_rate"]].to_string(index=False))
    print(f"Saved {sys.argv[1]}/obstacles_summary.csv")
EOF
exit $status

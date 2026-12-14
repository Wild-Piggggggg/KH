#!/usr/bin/env bash
# 按 docs/EXPERIMENT_CONVENTIONS.md 起跑主实验的多 seed 版本。
# 用法: scripts/multiseed/launch_main_multiseed.sh [seed ...]   (默认 42 43 44 45)
set -euo pipefail
cd /home/pengzegao/KH2/KH
PY=/home/pengzegao/anaconda3/envs/HW/bin/python
CONFIG=configs/main/rotowire_main.yaml
DATE=$(date +%Y%m%d)
GPUS=(0 1 2 3)
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(42 43 44 45)
for i in "${!SEEDS[@]}"; do
  seed="${SEEDS[$i]}"
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
  out="results/main/rotowire_${DATE}/rotowire_main__baseline__s${seed}"
  mkdir -p "$out/logs"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
    nohup setsid "$PY" -u scripts/train.py --config "$CONFIG" --seed "$seed" --output-dir "$out" \
    > "$out/logs/launch.log" 2>&1 < /dev/null &
  echo "seed $seed -> GPU $gpu -> $out (pid $!)"
done

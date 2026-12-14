#!/bin/bash
# 监控 Qwen3 A7 训练进度。
LOG=/home/pengzegao/KH2/KH/results/qwen3_pretrained_20261204/plus_matching__qwen3__s42/logs/train.log
while true; do
    if ! pgrep -f "train.py --config configs/embedding/qwen3_pretrained_a7.yaml" > /dev/null; then
        echo "[watch] 训练进程已退出 $(date '+%H:%M:%S')"
        break
    fi
    sleep 300
done

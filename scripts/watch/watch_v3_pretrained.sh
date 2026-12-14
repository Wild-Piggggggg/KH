#!/usr/bin/env bash
# 监控 v3-pretrained 实验：定期检查进度，失败的任务自动 resume。
#
# 用法:
#   nohup bash scripts/watch_v3_pretrained.sh > results/v3p_watch.log 2>&1 &
#
# 逻辑:
#   - 定期统计已完成的任务数
#   - 若主进程退出且仍有未完成任务（失败或被中断），自动用 --resume 续跑
#   - 全部完成后打印最终表格

set -u
cd /home/pengzegao/KH2/KH

OUT_ROOT=results/ablation_v3_pretrained_20261203
GPUS="0 1"
SEEDS="42 43 44"
LOG=results/v3_pretrained_run.log
MAX_ROUNDS=600         # 最多自动续跑 600 轮（每轮 5 分钟 ≈ 50 小时）
INTERVAL=300           # 每 5 分钟检查一次

total_expected=$(( 7 * 3 * 2 ))   # 7 组 × 3 seed × 2 arm

for round in $(seq 1 $MAX_ROUNDS); do
    sleep $INTERVAL

    done_n=$(find "$OUT_ROOT" -name summary.json -path "*/tables/*" 2>/dev/null | wc -l)
    running=$(pgrep -f "run_ablation_v3_pretrained.py --gpus" | wc -l)

    echo "[$(date '+%F %T')] round=$round  完成=$done_n/$total_expected  主进程=$running"

    # 全部完成
    if [ "$done_n" -ge "$total_expected" ]; then
        echo "[$(date '+%F %T')] 全部完成"
        /home/pengzegao/anaconda3/envs/HW/bin/python scripts/run_ablation_v3_pretrained.py \
            --collect-only --output-root "$OUT_ROOT" --seeds $SEEDS 2>&1 | tail -60
        exit 0
    fi

    # 主进程已退出但没跑完 -> 续跑
    if [ "$running" -eq 0 ]; then
        echo "[$(date '+%F %T')] 主进程退出，剩余 $((total_expected - done_n)) 个任务，自动 resume"
        /home/pengzegao/anaconda3/envs/HW/bin/python -u scripts/run_ablation_v3_pretrained.py \
            --gpus $GPUS --seeds $SEEDS --output-root "$OUT_ROOT" --resume \
            >> "$LOG" 2>&1 &
        sleep 30
    fi
done

echo "达到最大续跑轮数 $MAX_ROUNDS，退出监控"

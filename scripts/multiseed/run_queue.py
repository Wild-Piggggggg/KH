#!/usr/bin/env python
"""按 GPU 队列调度训练任务：每张卡最多 N 个并发进程。

用法（默认 0-3 号卡，每卡 2 个并发）::

    python scripts/multiseed/run_queue.py \
        --configs configs/ablation/constrained/*.yaml \
        --gpus 0 1 2 3 --per-gpu 2 --output-root results/ablation/constrained_20261214

每个配置跑一个 seed（默认 42），输出目录为
``<output-root>/<配置名>__s<seed>/``（符合 docs/EXPERIMENT_CONVENTIONS.md）。
已在运行或已完成的（存在 summary.json）会被跳过，可安全重复调用。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = "/home/pengzegao/anaconda3/envs/HW/bin/python"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_root = ROOT / args.output_root
    slots = [g for g in args.gpus for _ in range(args.per_gpu)]
    pending = []
    for cfg in args.configs:
        cfg_path = Path(cfg)
        if not cfg_path.is_absolute():
            cfg_path = ROOT / cfg_path
        name = cfg_path.stem
        out = out_root / f"{name}__s{args.seed}"
        if (out / "tables" / "summary.json").exists():
            print(f"[skip] {name}: already completed", flush=True)
            continue
        pending.append((name, cfg_path, out))

    running = []  # (proc, gpu, name, log_handle)
    free_slots = list(slots)
    print(f"[queue] {len(pending)} jobs, {len(slots)} slots", flush=True)
    while pending or running:
        while pending and free_slots:
            name, cfg_path, out = pending.pop(0)
            gpu = free_slots.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            log = (out / "launch.log").open("w")
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                       OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
            cmd = [PY, "-u", str(ROOT / "scripts/train.py"), "--config", str(cfg_path),
                   "--seed", str(args.seed), "--output-dir", str(out)]
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f"[start] {name} on GPU {gpu} pid {proc.pid}", flush=True)
            running.append((proc, gpu, name, log))
        time.sleep(20)
        for item in list(running):
            proc, gpu, name, log = item
            if proc.poll() is not None:
                log.close()
                print(f"[done] {name} GPU {gpu} exit {proc.returncode}", flush=True)
                running.remove(item)
                free_slots.append(gpu)
    print("[queue] all jobs finished", flush=True)


if __name__ == "__main__":
    main()

"""从原始 RotoWire JSON 生成 RotoWire-FG 的 src 文件。

背景
----
Wang (2019) 的 ``new_ncpcc`` 预处理产物在 Google Drive 上**缺少**
``src_train.norm.trim.ncp.txt``（train 的 src）。但 train 的 content plan ids
是有的，因此可以：

1. 从原始 RotoWire JSON（HF ``mrm8488/rotowire-sbnation``）重建 src；
2. 用官方的 ``create_content_plan_from_index.py`` 逻辑（``src.index(record)``）
   把 content plan 的记录字符串映射回 src 下标。

本脚本实现的生成逻辑严格对应官方 ``model/create_dataset.py`` 的
``box_prepro``：13 名球员 x 22 条球员记录 + 15 条主队记录 + 15 条客队记录，
外加 4 条特殊前缀记录（``<unk>`` / ``<blank>`` / ``<s>`` / ``</s>``）。

验证方式：对 valid split 生成 src，与官方 ``src_valid.norm.trim.ncp.txt``
逐行比对；若完全一致，则同一逻辑生成的 train src 可信。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

DELIM = "￨"
PAD_WORD = "<blank>"
UNK_WORD = "<unk>"
BOS_WORD = "<s>"
EOS_WORD = "</s>"
NA = "N/A"
NUM_PLAYERS = 13
HOME = "HOME"
AWAY = "AWAY"

# 与官方 create_dataset.py 完全一致
BS_KEYS = [
    "PLAYER-START_POSITION", "PLAYER-MIN", "PLAYER-PTS",
    "PLAYER-FGM", "PLAYER-FGA", "PLAYER-FG_PCT", "PLAYER-FG3M", "PLAYER-FG3A",
    "PLAYER-FG3_PCT", "PLAYER-FTM", "PLAYER-FTA", "PLAYER-FT_PCT", "PLAYER-OREB",
    "PLAYER-DREB", "PLAYER-REB", "PLAYER-AST", "PLAYER-TO", "PLAYER-STL", "PLAYER-BLK",
    "PLAYER-PF", "PLAYER-FIRST_NAME", "PLAYER-SECOND_NAME",
]

LS_KEYS = [
    "TEAM-PTS_QTR1", "TEAM-PTS_QTR2", "TEAM-PTS_QTR3", "TEAM-PTS_QTR4",
    "TEAM-PTS", "TEAM-FG_PCT", "TEAM-FG3_PCT", "TEAM-FT_PCT", "TEAM-REB",
    "TEAM-AST", "TEAM-TOV", "TEAM-WINS", "TEAM-LOSSES", "TEAM-CITY", "TEAM-NAME",
]


def _load_json_field(raw) -> dict:
    """HF parquet 中该字段可能是 json 字符串，也可能已是 dict。"""
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _special_records() -> List[str]:
    """4 条特殊前缀记录（官方 add_special_records）。"""
    return [
        DELIM.join([UNK_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([PAD_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([BOS_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([EOS_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
    ]


def _get_player_idxs(entry: dict) -> Tuple[List[str], List[str]]:
    """与官方 get_player_idxs 一致。"""
    box = _load_json_field(entry["box_score"])
    nplayers = len(box["PTS"])
    home_players, vis_players = [], []
    num_home, num_vis = 0, 0
    home_city = entry["home_city"]
    for i in range(nplayers):
        player_city = box["TEAM_CITY"][str(i)]
        if player_city == home_city:
            if len(home_players) < NUM_PLAYERS:
                home_players.append(str(i))
                num_home += 1
        else:
            if len(vis_players) < NUM_PLAYERS:
                vis_players.append(str(i))
                num_vis += 1

    if home_city == entry["vis_city"] and home_city == "Los Angeles":
        home_players, vis_players = [], []
        num_home, num_vis = 0, 0
        for i in range(nplayers):
            if len(vis_players) < NUM_PLAYERS:
                vis_players.append(str(i))
                num_vis += 1
            elif len(home_players) < NUM_PLAYERS:
                home_players.append(str(i))
                num_home += 1
    return home_players, vis_players


def build_src_line(entry: dict) -> str:
    """生成一行 src（与官方 box_prepro + add_special_records 一致）。"""
    box = _load_json_field(entry["box_score"])
    home_line = _load_json_field(entry["home_line"])
    vis_line = _load_json_field(entry["vis_line"])

    home_players, vis_players = _get_player_idxs(entry)
    records: List[str] = []

    for ii, player_list in enumerate([home_players, vis_players]):
        for j in range(NUM_PLAYERS):
            player_key = player_list[j] if j < len(player_list) else None
            player_name = box["PLAYER_NAME"][player_key] if player_key is not None else NA
            for key in BS_KEYS:
                rulkey = key.split("-", 1)[1]
                val = box[rulkey][player_key] if player_key is not None else NA
                records.append(
                    DELIM.join([
                        str(val).replace(" ", "_"),
                        str(player_name).replace(" ", "_"),
                        rulkey,
                        HOME if ii == 0 else AWAY,
                    ])
                )

    for key in LS_KEYS:
        records.append(
            DELIM.join([
                str(home_line[key]).replace(" ", "_"),
                str(home_line["TEAM-NAME"]).replace(" ", "_"),
                key,
                HOME,
            ])
        )
    for key in LS_KEYS:
        records.append(
            DELIM.join([
                str(vis_line[key]).replace(" ", "_"),
                str(vis_line["TEAM-NAME"]).replace(" ", "_"),
                key,
                AWAY,
            ])
        )

    return " ".join(_special_records() + records)


def load_raw_records(parquet_path: str) -> List[dict]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    return [{c: df.iloc[i][c] for c in df.columns} for i in range(len(df))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="原始 RotoWire parquet 路径")
    ap.add_argument("--out-src", required=True)
    ap.add_argument("--reference-src", default=None, help="官方 src 文件，用于逐行比对")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    raw = load_raw_records(args.raw)
    if args.limit:
        raw = raw[: args.limit]
    print(f"[gen] loaded {len(raw)} raw games from {args.raw}")

    generated = [build_src_line(entry) for entry in raw]
    with open(args.out_src, "w", encoding="utf-8") as f:
        f.write("\n".join(generated))
        f.write("\n")
    print(f"[gen] wrote {len(generated)} src lines -> {args.out_src}")

    if args.reference_src:
        with open(args.reference_src, encoding="utf-8") as f:
            ref = [ln.rstrip("\n") for ln in f]
        print(f"[gen] reference has {len(ref)} lines")
        n = min(len(ref), len(generated))
        exact = 0
        first_bad = None
        for i in range(n):
            if ref[i] == generated[i]:
                exact += 1
            elif first_bad is None:
                first_bad = i
        print(f"[gen] exact match: {exact}/{n}")
        if first_bad is not None:
            print(f"[gen] first mismatch at line {first_bad}")
            r = ref[first_bad].split()
            g = generated[first_bad].split()
            print(f"   ref recs={len(r)} gen recs={len(g)}")
            for k in range(min(len(r), len(g))):
                if r[k] != g[k]:
                    print(f"   first differing record idx {k}:\n     ref={r[k]}\n     gen={g[k]}")
                    break
        else:
            print("[gen] PERFECT: generated src == official src over compared prefix")


if __name__ == "__main__":
    main()

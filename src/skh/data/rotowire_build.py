"""复刻 Wang (2019) 的 RotoWire-FG 预处理流水线，生成 src 记录行。

官方流水线（``dataset/scripts``）：
    crawl/get_rotowire.py  -> 原始 JSON
    purification/clean.py  -> src_<split>.norm.tk.txt（基础记录）
    enrichment/add_feat.py -> src_<split>.norm.ext.txt（增强记录）

本模块把 ``purification`` + ``enrichment`` 两步合并实现，输入原始 RotoWire
JSON（HF ``mrm8488/rotowire-sbnation``），输出一行 src 记录。

记录行布局（共 630 条）：
    [0:4]    4 条特殊前缀记录：<unk> / <blank> / <s> / </s>
    [4:550]  26 名球员 x 21 条球员级记录（HOME 13 人 + AWAY 13 人）
    [550:580] 15 条 HOME team 基础记录 + 15 条 AWAY team 基础记录
    [580:590] 增强：TEAM-ARENA x2, TEAM-ALIAS x2, TEAM-PTS_HALF-* x2,
             TEAM-PTS_QTR-* x2
    [590:606] 增强：TEAM-PTS_*_DIFF-* x6, TEAM-PTS_SUM-* x2,
             TEAM-FG/FT 汇总 x6, TEAM-REB 汇总 x4
    [606:630] 增强：AWAY 队同上的 SUM/FG/FT/REB 汇总 x24

球员级属性（21 条，顺序固定）：
    START_POSITION, MIN, PTS, FGM, FGA, FG_PCT, FG3M, FG3A, FG3_PCT,
    FTM, FTA, FT_PCT, OREB, DREB, REB, AST, TOV, STL, BLK, PF, PLAYER_NAME
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

from .domain_knowledge import ARENAS, TEAM2ALIAS, TEAM2ARENAS

DELIM = "￨"
PAD_WORD = "<blank>"
UNK_WORD = "<unk>"
BOS_WORD = "<s>"
EOS_WORD = "</s>"
NA = "N/A"
NUM_PLAYERS = 13
HOME = "HOME"
AWAY = "AWAY"

# 球员级属性顺序（官方 create_dataset.py 的 bs_keys，去掉 FIRST_NAME/SECOND_NAME，
# 并把 PLAYER-TO 规范化为官方实际使用的 TOV；PLAYER_NAME 置于末尾）
PLAYER_ATTRS: List[str] = [
    "START_POSITION", "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A",
    "FG3_PCT", "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST", "TOV",
    "STL", "BLK", "PF", "PLAYER_NAME",
]

# team 级基础属性（官方 ls_keys，15 条）
TEAM_BASE_ATTRS: List[str] = [
    "TEAM-PTS_QTR1", "TEAM-PTS_QTR2", "TEAM-PTS_QTR3", "TEAM-PTS_QTR4",
    "TEAM-PTS", "TEAM-FG_PCT", "TEAM-FG3_PCT", "TEAM-FT_PCT", "TEAM-REB",
    "TEAM-AST", "TEAM-TOV", "TEAM-WINS", "TEAM-LOSSES", "TEAM-CITY", "TEAM-NAME",
]

NUM2ORD = {1: "FIRST", 2: "SECOND", 3: "THIRD", 4: "FOURTH"}

# 原始 RotoWire JSON 的 box_score 键名与 src 记录属性名的差异。
# 例如 JSON 用 "TO"（turnovers），src 用 "TOV"。
PLAYER_ATTR_TO_RAW: Dict[str, str] = {
    "TOV": "TO",
}


def _load_json_field(raw) -> dict:
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _special_records() -> List[str]:
    return [
        DELIM.join([UNK_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([PAD_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([BOS_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
        DELIM.join([EOS_WORD, PAD_WORD, PAD_WORD, PAD_WORD]),
    ]


def _get_player_idxs(entry: dict) -> Tuple[List[str], List[str]]:
    """与官方 ``get_player_idxs`` 完全一致（含 Los Angeles 特例）。"""
    box = _load_json_field(entry["box_score"])
    nplayers = len(box["PTS"])
    home_players: List[str] = []
    vis_players: List[str] = []
    home_city = entry["home_city"]
    for i in range(nplayers):
        player_city = box["TEAM_CITY"][str(i)]
        if player_city == home_city:
            if len(home_players) < NUM_PLAYERS:
                home_players.append(str(i))
        else:
            if len(vis_players) < NUM_PLAYERS:
                vis_players.append(str(i))

    if home_city == entry["vis_city"] and home_city == "Los Angeles":
        home_players, vis_players = [], []
        for i in range(nplayers):
            if len(vis_players) < NUM_PLAYERS:
                vis_players.append(str(i))
            elif len(home_players) < NUM_PLAYERS:
                home_players.append(str(i))
    return home_players, vis_players


def _base_records(entry: dict) -> List[str]:
    """基础 src 记录（不含 4 条前缀）：26 球员 + 15 HOME + 15 AWAY。"""
    box = _load_json_field(entry["box_score"])
    home_line = _load_json_field(entry["home_line"])
    vis_line = _load_json_field(entry["vis_line"])

    home_players, vis_players = _get_player_idxs(entry)
    records: List[str] = []

    for ii, player_list in enumerate([home_players, vis_players]):
        for j in range(NUM_PLAYERS):
            player_key = player_list[j] if j < len(player_list) else None
            player_name = box["PLAYER_NAME"][player_key] if player_key is not None else NA
            for attr in PLAYER_ATTRS:
                raw_attr = PLAYER_ATTR_TO_RAW.get(attr, attr)
                val = box[raw_attr][player_key] if player_key is not None else NA
                # 原始 JSON 中未出场的球员其数值字段为 null，官方统一写成 'N/A'
                if val is None:
                    val = NA
                records.append(
                    DELIM.join([
                        str(val).replace(" ", "_"),
                        str(player_name).replace(" ", "_"),
                        attr,
                        HOME if ii == 0 else AWAY,
                    ])
                )

    for attr in TEAM_BASE_ATTRS:
        records.append(
            DELIM.join([
                str(home_line[attr]).replace(" ", "_"),
                str(home_line["TEAM-NAME"]).replace(" ", "_"),
                attr,
                HOME,
            ])
        )
    for attr in TEAM_BASE_ATTRS:
        records.append(
            DELIM.join([
                str(vis_line[attr]).replace(" ", "_"),
                str(vis_line["TEAM-NAME"]).replace(" ", "_"),
                attr,
                AWAY,
            ])
        )
    return records


def _get_arena_old_new(hometeam: str, year: int) -> int:
    if (hometeam == "Jazz" and year <= 2015) \
            or (hometeam == "Kings" and year <= 2016) \
            or (hometeam == "Suns" and year <= 2015):
        return 1
    return 0


def _add_arena_and_alias(records: List[str], summary: str, entry: dict) -> List[str]:
    """对应 add_feat.py 的 ``get_arena``。"""
    out = list(records)

    hometeam = awayteam = None
    for r in records:
        _cell, ent_type, rcd_type, ha = r.split(DELIM)
        if ha == HOME and rcd_type.startswith("TEAM"):
            hometeam = ent_type
        if ha == AWAY and rcd_type.startswith("TEAM"):
            awayteam = ent_type
        if hometeam and awayteam:
            break
    if hometeam is None or awayteam is None:
        return out

    # 从摘要首句中找 arena 名
    first_sent = summary.split(" . ")[0].strip()
    arena_set = set(ARENAS)
    this_arena = None
    for word in first_sent.split():
        if word in arena_set:
            this_arena = word
            break

    if this_arena is None:
        year = int(str(entry["day"]).split("_")[-1])
        this_arena = TEAM2ARENAS[hometeam][_get_arena_old_new(hometeam, year)]

    out.append(DELIM.join([this_arena, hometeam, "TEAM-ARENA", HOME]))
    out.append(DELIM.join(["N/A", awayteam, "TEAM-ARENA", AWAY]))
    out.append(DELIM.join([TEAM2ALIAS.get(hometeam, "N/A"), hometeam, "TEAM-ALIAS", HOME]))
    out.append(DELIM.join([TEAM2ALIAS.get(awayteam, "N/A"), awayteam, "TEAM-ALIAS", AWAY]))
    return out


def _game_points(records: List[str]) -> List[str]:
    """对应 add_feat.py 的 ``game_points``：半场/三分节得分 + 各节差值。"""
    out = list(records)
    team_points: Dict[str, Dict[int, int]] = {}
    team_names: Dict[str, str] = {}

    for r in records:
        cell, ent_type, rcd_type, ha = r.split(DELIM)
        if rcd_type.startswith("TEAM-PTS_QTR"):
            quarter = int(rcd_type.strip("TEAM-PTS_QTR"))
            team_points.setdefault(ha, {})[quarter] = int(cell)
        if rcd_type.startswith("TEAM"):
            team_names[ha] = ent_type

    combo: Dict[str, Dict[str, int]] = {HOME: {}, AWAY: {}}
    for team in (HOME, AWAY):
        tp = team_points[team]
        combo[team]["1st_half"] = tp[1] + tp[2]
        combo[team]["2nd_half"] = tp[3] + tp[4]
        combo[team]["first_three_quarter"] = combo[team]["1st_half"] + tp[3]
        combo[team]["last_three_quarter"] = tp[2] + combo[team]["2nd_half"]

    first_half_diff = combo[HOME]["1st_half"] - combo[AWAY]["1st_half"]
    second_half_diff = combo[HOME]["2nd_half"] - combo[AWAY]["2nd_half"]
    total_diff = (
        combo[HOME]["1st_half"] + combo[HOME]["2nd_half"]
        - (combo[AWAY]["1st_half"] + combo[AWAY]["2nd_half"])
    )
    quarter_diffs = {i: team_points[HOME][i] - team_points[AWAY][i] for i in range(1, 5)}

    for team in (HOME, AWAY):
        out.append(DELIM.join([str(combo[team]["1st_half"]), team_names[team], "TEAM-PTS_HALF-FIRST", team]))
        out.append(DELIM.join([str(combo[team]["2nd_half"]), team_names[team], "TEAM-PTS_HALF-SECOND", team]))
        out.append(DELIM.join([str(combo[team]["first_three_quarter"]), team_names[team], "TEAM-PTS_QTR-1to3", team]))
        out.append(DELIM.join([str(combo[team]["last_three_quarter"]), team_names[team], "TEAM-PTS_QTR-2to4", team]))

    def _append_diff(value: int, attr: str) -> None:
        team = HOME if value > 0 else AWAY
        out.append(DELIM.join([str(abs(value)), team_names[team], attr, team]))
        other = AWAY if team == HOME else HOME
        out.append(DELIM.join(["N/A", team_names[other], attr, other]))

    _append_diff(first_half_diff, "TEAM-PTS_HALF_DIFF-FIRST")
    _append_diff(second_half_diff, "TEAM-PTS_HALF_DIFF-SECOND")
    _append_diff(total_diff, "TEAM-PTS_TOTAL_DIFF")
    for i in range(1, 5):
        _append_diff(quarter_diffs[i], f"TEAM-PTS_QTR_DIFF-{NUM2ORD[i]}")

    return out


def _get_sums(records: List[str]) -> List[str]:
    """对应 add_feat.py 的 ``get_sums``：由球员数据汇总的 team 级统计。"""
    out = list(records)
    team_names: Dict[str, str] = {}
    for r in records:
        _cell, ent_type, rcd_type, ha = r.split(DELIM)
        if rcd_type.startswith("TEAM"):
            team_names[ha] = ent_type

    stats = {
        HOME: {"start": 0, "bench": 0, "fg_a": 0, "fg_m": 0, "fg3_a": 0, "fg3_m": 0,
               "ft_a": 0, "ft_m": 0, "oreb": 0, "dreb": 0, "stl": 0, "blk": 0},
        AWAY: {"start": 0, "bench": 0, "fg_a": 0, "fg_m": 0, "fg3_a": 0, "fg3_m": 0,
               "ft_a": 0, "ft_m": 0, "oreb": 0, "dreb": 0, "stl": 0, "blk": 0},
    }
    player2pts: Dict[str, Dict[str, Dict[str, object]]] = {HOME: {}, AWAY: {}}

    for r in records:
        cell, ent_type, rcd_type, ha = r.split(DELIM)
        if rcd_type.startswith("TEAM") or rcd_type.startswith("GAME"):
            continue
        if ent_type not in player2pts[ha]:
            player2pts[ha][ent_type] = {"pts": 0, "start": None}
        if rcd_type == "PTS" and cell != NA:
            player2pts[ha][ent_type]["pts"] = int(cell)
        if rcd_type == "START_POSITION":
            player2pts[ha][ent_type]["start"] = cell

        if cell == NA:
            continue
        val = int(cell) if cell.isdigit() else cell
        if rcd_type == "FGA":
            stats[ha]["fg_a"] += val
        elif rcd_type == "FGM":
            stats[ha]["fg_m"] += val
        elif rcd_type == "FG3A":
            stats[ha]["fg3_a"] += val
        elif rcd_type == "FG3M":
            stats[ha]["fg3_m"] += val
        elif rcd_type == "FTA":
            stats[ha]["ft_a"] += val
        elif rcd_type == "FTM":
            stats[ha]["ft_m"] += val
        elif rcd_type == "OREB":
            stats[ha]["oreb"] += val
        elif rcd_type == "DREB":
            stats[ha]["dreb"] += val
        elif rcd_type == "STL":
            stats[ha]["stl"] += val
        elif rcd_type == "BLK":
            stats[ha]["blk"] += val

    for team in (HOME, AWAY):
        players = player2pts[team]
        start_pts = [int(v["pts"]) for v in players.values() if v["start"] != NA]
        bench_pts = [int(v["pts"]) for v in players.values() if v["start"] == NA]
        stats[team]["start"] = sum(start_pts)
        stats[team]["bench"] = sum(bench_pts)

    for team in (HOME, AWAY):
        s = stats[team]
        tname = team_names[team]
        out.append(DELIM.join([str(s["start"]), tname, "TEAM-PTS_SUM-START", team]))
        out.append(DELIM.join([str(s["bench"]), tname, "TEAM-PTS_SUM-BENCH", team]))
        out.append(DELIM.join([str(s["fg_a"]), tname, "TEAM-FGA", team]))
        out.append(DELIM.join([str(s["fg_m"]), tname, "TEAM-FGM", team]))
        out.append(DELIM.join([str(s["ft_a"]), tname, "TEAM-FTA", team]))
        out.append(DELIM.join([str(s["ft_m"]), tname, "TEAM-FTM", team]))
        out.append(DELIM.join([str(s["fg3_a"]), tname, "TEAM-FG3A", team]))
        out.append(DELIM.join([str(s["fg3_m"]), tname, "TEAM-FG3M", team]))
        out.append(DELIM.join([str(s["oreb"]), tname, "TEAM-OREB", team]))
        out.append(DELIM.join([str(s["dreb"]), tname, "TEAM-DREB", team]))
        out.append(DELIM.join([str(s["stl"]), tname, "TEAM-STL", team]))
        out.append(DELIM.join([str(s["blk"]), tname, "TEAM-BLK", team]))

    return out


def build_src_line(entry: dict, summary: Optional[str] = None) -> str:
    """生成一行完整的 src 记录。"""
    if summary is None:
        raw_sum = entry.get("summary", "")
        if isinstance(raw_sum, (list, tuple)):
            summary = " ".join(str(x) for x in raw_sum)
        else:
            summary = str(raw_sum)

    records = _base_records(entry)
    records = _add_arena_and_alias(records, summary, entry)
    records = _game_points(records)
    records = _get_sums(records)
    return " ".join(_special_records() + records)


def build_content_plan_ids(src_line: str, plan_records: List[str]) -> List[str]:
    """官方 ``create_dataset.py`` 的映射逻辑：``src.index(record)``，找不到则为 '0'。

    注意：官方用 ``x.index(record)``，取**首次出现**的下标。由于 src 中存在
    重复记录（如两个球员同分），这里保持与官方完全一致的行为。
    """
    inputs = src_line.split()
    ids = []
    for record in plan_records:
        try:
            ids.append(str(inputs.index(record)))
        except ValueError:
            ids.append("0")
    return ids

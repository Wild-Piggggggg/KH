"""RotoWire-FG 的领域常量与静态知识表。

复刻 Wang (2019) ``dataset/scripts/purification/domain_knowledge.py`` 中
本项目需要的部分（该文件依赖 ``nba_api``，此处只抽取静态表，避免重依赖）。

``ARENAS`` / ``TEAM2ALIAS`` / ``TEAM2ARENAS`` 用于 ``add_feat.py`` 的
arena 与 alias 增强；``LINE_KEYS_EXT`` 是 40 条增强后的 team 级属性名。
"""

from __future__ import annotations

from typing import Dict, List

ARENAS: List[str] = [
    "AT_&_T_Center",
    "Air_Canada_Centre",
    "American_Airlines_Arena",
    "American_Airlines_Center",
    "Amway_Center",
    "BMO_Harris_Bradley_Center",
    "Bankers_Life_Fieldhouse",
    "Barclays_Center",
    "Chesapeake_Energy_Arena",
    "EnergySolutions_Arena",
    "Fed_Ex_Forum_Arena",
    "Golden_One_Center",
    "Madison_Square_Garden",
    "Mexico_City_Arena",
    "Moda_Center",
    "Oracle_Arena",
    "Pepsi_Center",
    "Philips_Arena",
    "Quicken_Loans_Arena",
    "Sleep_Train_Arena",
    "Smoothie_King_Center",
    "Spectrum_Center",
    "Staples_Center",
    "TD_Garden",
    "Talking_Stick_Resort_Arena",
    "Target_Center",
    "The_Palace_of_Auburn_Hills",
    "Time_Warner_Cable_Arena",
    "Toyota_Center",
    "US_Airways_Center",
    "United_Center",
    "Verizon_Center",
    "Vivint_Smart_Home_Arena",
    "Wells_Fargo_Center",
]

TEAM2ALIAS: Dict[str, str] = {
    "76ers": "Sixers",
    "Thunder": "OKC",
    "Cavaliers": "Cavs",
    "Mavericks": "Mavs",
    "Timberwolves": "Wolves",
}

# Jazz: EnergySolutions_Arena renamed as Vivint_Smart_Home_Arena in 2015
# Kings: used Sleep_Train_Arena before Golden_One_Center
# Suns: Talking_Stick_Resort_Arena was US_Airways_Center before 2015
# Lakers and Clippers share Staples_Center
TEAM2ARENAS: Dict[str, List[str]] = {
    "76ers": ["Wells_Fargo_Center"],
    "Bucks": ["BMO_Harris_Bradley_Center"],
    "Bulls": ["United_Center"],
    "Cavaliers": ["Quicken_Loans_Arena"],
    "Celtics": ["TD_Garden"],
    "Clippers": ["Staples_Center"],
    "Grizzlies": ["Fed_Ex_Forum_Arena"],
    "Hawks": ["Philips_Arena"],
    "Heat": ["American_Airlines_Arena"],
    "Hornets": ["Spectrum_Center"],
    "Jazz": ["Vivint_Smart_Home_Arena", "EnergySolutions_Arena"],
    "Kings": ["Golden_One_Center", "Sleep_Train_Arena"],
    "Knicks": ["Madison_Square_Garden"],
    "Lakers": ["Staples_Center"],
    "Magic": ["Amway_Center"],
    "Mavericks": ["American_Airlines_Center"],
    "Nets": ["Barclays_Center"],
    "Nuggets": ["Pepsi_Center"],
    "Pacers": ["Bankers_Life_Fieldhouse"],
    "Pelicans": ["Smoothie_King_Center"],
    "Pistons": ["The_Palace_of_Auburn_Hills"],
    "Raptors": ["Air_Canada_Center"],
    "Rockets": ["Toyota_Center"],
    "Spurs": ["AT_&_T_Center"],
    "Suns": ["Talking_Stick_Resort_Arena", "US_Airways_Center"],
    "Thunder": ["Chesapeake_Energy_Arena"],
    "Timberwolves": ["Target_Center"],
    "Trail_Blazers": ["Moda_Center"],
    "Warriors": ["Oracle_Arena"],
    "Wizards": ["Verizon_Center"],
}

LINE_KEYS_EXT: List[str] = [
    "TEAM-PTS",
    "TEAM-PTS_HALF-FIRST", "TEAM-PTS_HALF-SECOND", "TEAM-PTS_HALF_DIFF-FIRST", "TEAM-PTS_HALF_DIFF-SECOND",
    "TEAM-PTS_QTR1", "TEAM-PTS_QTR2", "TEAM-PTS_QTR3", "TEAM-PTS_QTR4",
    "TEAM-PTS_QTR-1to3", "TEAM-PTS_QTR-2to4",
    "TEAM-PTS_QTR_DIFF-FIRST", "TEAM-PTS_QTR_DIFF-SECOND", "TEAM-PTS_QTR_DIFF-THIRD",
    "TEAM-PTS_QTR_DIFF-FOURTH",
    "TEAM-PTS_SUM-BENCH", "TEAM-PTS_SUM-START", "TEAM-PTS_TOTAL_DIFF",
    "TEAM-FG3A", "TEAM-FG3M", "TEAM-FG3_PCT", "TEAM-FGA", "TEAM-FGM", "TEAM-FG_PCT",
    "TEAM-FTA", "TEAM-FTM", "TEAM-FT_PCT",
    "TEAM-REB", "TEAM-OREB", "TEAM-DREB",
    "TEAM-AST", "TEAM-BLK", "TEAM-STL", "TEAM-TOV",
    "TEAM-WINS", "TEAM-LOSSES",
    "TEAM-ALIAS", "TEAM-ARENA", "TEAM-CITY", "TEAM-NAME",
]

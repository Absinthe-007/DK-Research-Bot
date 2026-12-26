"""
Builds data/past_meetings.json.gz: for every player in the bot's database, his last two games against each team from
the seasons BEFORE the database starts. Used only to fill "Last 2 games against ..." on the page; never by projections.

Past seasons don't change, so this is run by hand (once a year is plenty), not by the scheduled jobs:
    python -m scripts.build_past_meetings <folder with the source files>
Source files (free): nflverse stats_player_week_YYYY.parquet as nfl_YYYY, its schedules games.parquet, players.parquet;
sportsdataverse ESPN player_box_YYYY.parquet as nba_YYYY (YYYY = the year the season ends).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "past_meetings.json.gz"
NFL_SEASONS, NBA_SEASONS = range(2016, 2025), range(2016, 2026)      # the database covers everything after these
NFL_TEAM = {"LA": "LAR", "WAS": "WSH", "OAK": "LV", "SD": "LAC", "STL": "LAR"}
NFL_COLS = {"completions": "completions", "attempts": "pass_attempts", "passing_yards": "pass_yds",
            "passing_tds": "pass_tds", "passing_interceptions": "interceptions", "carries": "carries",
            "rushing_yards": "rush_yds", "rushing_tds": "rush_tds", "targets": "targets", "receptions": "receptions",
            "receiving_yards": "rec_yds", "receiving_tds": "rec_tds", "def_sacks": "sacks", "def_qb_hits": "qb_hits",
            "def_pass_defended": "passes_defended", "def_interceptions": "def_int", "fg_made": "fgm", "pat_made": "xpm"}
NBA_COLS = {"minutes": "minutes", "points": "pts", "rebounds": "reb", "assists": "ast",
            "three_point_field_goals_made": "fg3m", "steals": "stl", "blocks": "blk", "turnovers": "tov"}


def nfl(src: Path, seasons) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(src / f"nfl_{y}.parquet") for y in seasons], ignore_index=True)
    d = d[d.season_type.isin(["REG", "POST"])]
    ids = pd.read_parquet(src / "players.parquet")[["gsis_id", "espn_id"]].dropna().drop_duplicates("gsis_id")
    sch = pd.read_parquet(src / "games.parquet")[["game_id", "gameday", "home_team", "home_score", "away_score"]]
    d = d.merge(ids, left_on="player_id", right_on="gsis_id").merge(sch, on="game_id")
    home = d.team == d.home_team
    out = d[list(NFL_COLS)].rename(columns=NFL_COLS).fillna(0).astype(float)
    # ESPN's total tackles = solo + with-assist + assists
    out["tackles"] = d[["def_tackles_solo", "def_tackles_with_assist", "def_tackle_assists"]].fillna(0).sum(axis=1)
    return out.assign(espn=d.espn_id.astype(float).astype(int).astype(str), d=d.gameday.astype(str),
                      opp=d.opponent_team.replace(NFL_TEAM), h=home.astype(int),
                      pf=d.home_score.where(home, d.away_score), pa=d.away_score.where(home, d.home_score))


def nba(src: Path, seasons) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(src / f"nba_{y}.parquet") for y in seasons], ignore_index=True)
    d["minutes"] = pd.to_numeric(d.minutes, errors="coerce")
    d = d[d.season_type.isin([2, 3, 5]) & (d.minutes > 0) & d.athlete_id.notna()]       # regular season, playoffs, play-in
    out = d[list(NBA_COLS)].rename(columns=NBA_COLS).apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    return out.assign(espn=d.athlete_id.astype(int).astype(str), d=d.game_date.astype(str).str[:10],
                      opp=d.opponent_team_abbreviation, h=(d.home_away == "home").astype(int),
                      pf=pd.to_numeric(d.team_score), pa=pd.to_numeric(d.opponent_team_score))


def pack(d: pd.DataFrame, sport: str, espn_ids: set[str], teams: set[str]) -> dict:
    meta = ["espn", "d", "opp", "h", "pf", "pa"]
    d = d[d.espn.isin(espn_ids) & d.opp.isin(teams)].drop_duplicates(["espn", "d"]).sort_values("d", ascending=False)
    stats, out = [c for c in d.columns if c not in meta], {}
    for r in d.groupby(["espn", "opp"]).head(2).to_dict("records"):
        s = {k: round(r[k], 1) for k in stats if sport == "NBA" or r[k]}
        if sport == "NBA":
            s["pra"] = round(s["pts"] + s["reb"] + s["ast"], 1)
        out.setdefault(r["espn"], {}).setdefault(r["opp"], []).append(
            {"d": r["d"], "o": r["opp"], "h": r["h"], "pf": int(r["pf"]), "pa": int(r["pa"]), "s": s})
    return out


def main(src: Path) -> None:
    from sqlalchemy import create_engine, text

    from app.config import get_settings
    eng = create_engine(get_settings().database_url.replace("+asyncpg", "+psycopg2"))
    res = {}
    with eng.connect() as c:
        for sport, d in (("NFL", nfl(src, NFL_SEASONS)), ("NBA", nba(src, NBA_SEASONS))):
            ids = {r[0] for r in c.execute(text("SELECT espn_id FROM players WHERE sport=:s"), {"s": sport})}
            teams = {r[0] for r in c.execute(text("SELECT abbr FROM teams WHERE sport=:s"), {"s": sport})}
            res[sport] = pack(d, sport, ids, teams)
            print(sport, len(res[sport]), "players")
    raw = json.dumps({"since": {"NFL": NFL_SEASONS[0], "NBA": NBA_SEASONS[0] - 1}, "sports": res}, separators=(",", ":"))
    OUT.write_bytes(gzip.compress(raw.encode(), 9, mtime=0))
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

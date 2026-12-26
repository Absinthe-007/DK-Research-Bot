"""
Export the GitHub Pages data (docs/data/board.json): expected stat lines for every
player in upcoming games, game context (weather, rest, injuries) and projection accuracy.
No prices on the main statboard; full pick ledger, CLV, and steam deltas in `record`.
"""
from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import text

from app.db.base import session_scope
from app.db.reference import ESPN_PATH
from app.engine.risk import game_risk, pick_news
from app.ingestion.http import http
from app.engine.calibration import DEFAULT_SHRINK, apply_shrink, fit_shrink
from app.engine.odds_math import devig_shin, implied_prob
from app.engine.record import breakdown, side_record
from app.engine.scanner import jsonable
from app.engine.statboard import NBA_STATS, NFL_STATS

log = logging.getLogger(__name__)
OUT = Path(__file__).resolve().parent.parent / "docs" / "data"

GAMES_SQL = """
SELECT g.id, g.start_time, g.week, ht.abbr home, at.abbr away,
       ht.name home_name, at.name away_name, v.name venue, v.indoor, v.city,
       (SELECT row_to_json(w) FROM (SELECT temp_f, wind_mph, wind_gust_mph, precip_prob,
            short_forecast, source, captured_at FROM weather_forecasts wf
            WHERE wf.game_id=g.id ORDER BY captured_at DESC LIMIT 1) w) weather,
       (SELECT json_agg(r) FROM (SELECT t.abbr, tr.days_rest, tr.is_b2b, tr.is_3in4,
            tr.off_bye, tr.short_week FROM team_rest tr JOIN teams t ON t.id=tr.team_id
            WHERE tr.game_id=g.id) r) rest
FROM games g
JOIN teams ht ON ht.id=g.home_team_id
JOIN teams at ON at.id=g.away_team_id
LEFT JOIN venues v ON v.id=g.venue_id
WHERE g.sport=:sp AND g.start_time > now() - interval '4 hours'
  AND g.start_time < now() + interval '8 days'
  AND g.season_type IN (2,3)
ORDER BY g.start_time
"""

def _adjusted_on() -> bool:
    from app.engine.adjust import adjusted_enabled
    return adjusted_enabled()


PROJ_SQL = """
SELECT sp.game_id, sp.player_id, sp.stat,
       sp.mean * (CASE WHEN :use_adj THEN COALESCE(adj.factor, 1) ELSE 1 END) AS mean,
       sp.lo * (CASE WHEN :use_adj THEN COALESCE(adj.factor, 1) ELSE 1 END) AS lo,
       sp.hi * (CASE WHEN :use_adj THEN COALESCE(adj.factor, 1) ELSE 1 END) AS hi,
       sp.mean AS orig_mean, (CASE WHEN :use_adj THEN adj.factor END) AS adj_factor, adj.p_active AS adj_p_active,
       sp.anchored, sp.last5, sp.season_avg, sp.sample,
       p.full_name, p.position, p.team_abbr, p.headshot
FROM stat_projections sp
LEFT JOIN adjusted_stat_projections adj
       ON adj.game_id=sp.game_id AND adj.player_id=sp.player_id AND adj.stat=sp.stat
JOIN players p ON p.id=sp.player_id
JOIN games g ON g.id=sp.game_id
WHERE sp.sport=:sp AND g.start_time > now() - interval '4 hours' AND NOT g.completed
"""

INJ_SQL = """
SELECT latest.player_id, latest.player, latest.team, latest.status, latest.injury, latest.comment, latest.return_date,
       pl.position pos FROM (
  SELECT DISTINCT ON (COALESCE(player_id::text, player_name_raw))
         player_id, player_name_raw player, team_abbr team,
         status, injury, comment, return_date
  FROM injury_reports
  WHERE sport=:sp AND captured_at > now() - interval '36 hours'
  ORDER BY COALESCE(player_id::text, player_name_raw), captured_at DESC
) latest
LEFT JOIN players pl ON pl.id = latest.player_id
WHERE latest.status IN ('Out','Doubtful','Questionable','Day-To-Day','IR','PUP','Suspended')
"""

# Players who cannot play never get a stat line, even if an older projection row is still in the table.
UNAVAILABLE = ("Out", "IR", "PUP", "Suspended")

ACC_SQL = """
SELECT stat, COUNT(actual) n, COUNT(*) listed,
       AVG(ABS(actual-mean)) mae,
       AVG(actual-mean) bias,
       AVG(CASE WHEN actual IS NULL THEN NULL WHEN actual BETWEEN lo AND hi THEN 1.0 ELSE 0.0 END) in_range,
       AVG(mean) FILTER (WHERE actual IS NOT NULL) avg_proj,
       AVG(actual) avg_actual,
       COUNT(actual)::float / NULLIF(COUNT(*), 0) played_pct
FROM stat_projections sp JOIN games g ON g.id=sp.game_id
WHERE sp.sport=:sp AND g.completed AND g.boxscore_loaded
  AND g.start_time > now() - make_interval(days => :days)
GROUP BY stat
"""

# Coverage: of everyone who actually got on the floor/field in the graded games, how many had a projection.
COVER_SQL = """
WITH gg AS (SELECT g.id FROM games g
            WHERE g.sport=:sp AND g.completed AND g.boxscore_loaded
              AND g.start_time > now() - make_interval(days => :days)
              AND EXISTS (SELECT 1 FROM stat_projections sp WHERE sp.game_id=g.id)),
     played AS (SELECT game_id, player_id FROM {box}
                WHERE game_id IN (SELECT id FROM gg) {played_filter})
SELECT (SELECT COUNT(*) FROM gg) games,
       COUNT(*) played,
       COUNT(*) FILTER (WHERE EXISTS (
           SELECT 1 FROM stat_projections sp
           WHERE sp.game_id=played.game_id AND sp.player_id=played.player_id)) projected
FROM played
"""

RECENT_SQL = """
SELECT g.start_time, ht.abbr home, at.abbr away, p.full_name player, p.team_abbr team,
       sp.stat, sp.mean, sp.lo, sp.hi, sp.actual
FROM stat_projections sp
JOIN players p ON p.id=sp.player_id
JOIN games g ON g.id=sp.game_id
JOIN teams ht ON ht.id=g.home_team_id
JOIN teams at ON at.id=g.away_team_id
WHERE sp.sport=:sp AND sp.actual IS NOT NULL AND sp.stat = ANY(:stats)
ORDER BY g.start_time DESC, sp.mean DESC LIMIT 300
"""

# DraftKings main two-way line for every projected player/market, ordered by closeness to 50/50.
LINES_SQL = """
SELECT pr.game_id, pr.player_id, pr.market_key, e.side, e.line, e.price,
       e.model_prob, e.edge, e.flagged, ps.price_estimated
FROM edges e
JOIN projections pr ON pr.id=e.projection_id
JOIN prop_snapshots ps ON ps.id=e.prop_snapshot_id
JOIN games g ON g.id=pr.game_id
WHERE e.sport=:sp AND e.kind='ou'
  AND g.start_time > now() - interval '4 hours' AND NOT g.completed
ORDER BY pr.game_id, pr.player_id, pr.market_key, ABS(e.price - (-110)) ASC
"""

# Latest DraftKings game lines (spread / total / moneyline) per upcoming game.
GAME_LINES_SQL = """
SELECT DISTINCT ON (o.game_id, o.market_type, o.side)
       o.game_id, o.market_type, o.side, o.price, o.point
FROM odds_snapshots o JOIN games g ON g.id=o.game_id
WHERE g.sport=:sp AND g.start_time > now() - interval '4 hours' AND NOT g.completed
ORDER BY o.game_id, o.market_type, o.side, o.captured_at DESC
"""

# Graded record of every play the model flagged (frozen at its last pre-game price).
PICKS_SUMMARY_SQL = """
SELECT sport,
       COUNT(*) FILTER (WHERE result IN ('win','loss')) n,
       COUNT(*) FILTER (WHERE result='win') wins,
       COUNT(*) FILTER (WHERE result='loss') losses,
       COUNT(*) FILTER (WHERE result IN ('push','void')) voids,
       COALESCE(SUM(profit_units) FILTER (WHERE result IN ('win','loss')), 0) units,
       AVG(model_prob) FILTER (WHERE result IN ('win','loss')) avg_model_prob
FROM picks GROUP BY sport
"""

# Freshness: last-7-days tally, picks graded in the last 24h and the latest graded game, per sport.
PICKS_FRESH_SQL = """
SELECT pk.sport,
       COUNT(*) FILTER (WHERE pk.result IN ('win','loss') AND g.start_time > now() - interval '7 days') n7,
       COUNT(*) FILTER (WHERE pk.result='win' AND g.start_time > now() - interval '7 days') wins7,
       COUNT(*) FILTER (WHERE pk.result='loss' AND g.start_time > now() - interval '7 days') losses7,
       COALESCE(SUM(pk.profit_units) FILTER (WHERE pk.result IN ('win','loss')
                AND g.start_time > now() - interval '7 days'), 0) units7,
       COUNT(*) FILTER (WHERE pk.result IN ('win','loss') AND g.start_time > now() - interval '24 hours') n24h,
       MAX(g.start_time) last_game
FROM picks pk JOIN games g ON g.id=pk.game_id
WHERE pk.result IN ('win','loss','push')
GROUP BY pk.sport
"""

PICKS_RECENT_SQL = """
SELECT pk.sport, g.start_time, p.full_name player, p.team_abbr team,
       pk.market_key, pk.kind, pk.side, pk.line, pk.price, pk.first_price, pk.close_price,
       pk.model_prob, pk.edge, pk.actual, pk.result, pk.profit_units
FROM picks pk JOIN players p ON p.id=pk.player_id JOIN games g ON g.id=pk.game_id
WHERE pk.result IN ('win','loss','push')
ORDER BY g.start_time DESC, pk.id DESC LIMIT 40
"""

# Every graded play with the fields the breakdowns need (calibration, market type, CLV).
PICKS_GRADED_SQL = """
SELECT pk.sport, pk.game_id, pk.player_id, pk.market_key, pk.kind, pk.side,
       pk.price, pk.first_price, pk.close_price, pk.model_prob, pk.edge,
       pk.result, pk.profit_units
FROM picks pk JOIN games g ON g.id=pk.game_id
WHERE pk.result IN ('win','loss','push')
  AND g.start_time > now() - interval '30 days'
"""

# Every graded over/under pick since launch, for the over vs under scorecard.
PICKS_SIDE_SQL = """
SELECT sport, kind, side, price, model_prob, result, profit_units
FROM picks WHERE kind='ou' AND result IN ('win','loss')
"""

# Plays currently flagged for upcoming games (the model's biggest disagreements with DraftKings).
LEANS_SQL = """
SELECT pk.sport, g.id game_id, g.start_time, p.full_name player, p.team_abbr team,
       pk.market_key, pk.kind, pk.side, pk.line, pk.price, pk.first_price,
       pk.model_prob, pk.edge, pk.proj_mean, pk.usage_factor
FROM picks pk JOIN players p ON p.id=pk.player_id JOIN games g ON g.id=pk.game_id
WHERE pk.active AND pk.result IS NULL AND g.start_time > now() AND NOT g.completed
ORDER BY pk.edge DESC LIMIT 60
"""


# Full-history accuracy, aggregated in SQL so the page can show it by position and by player
# without shipping every graded line. Written to docs/data/accuracy.json (separate from board.json).
ACC_POS_SQL = """
SELECT p.position pos, sp.stat, COUNT(sp.actual) n,
COUNT(DISTINCT sp.player_id) FILTER (WHERE sp.actual IS NOT NULL) players,
AVG(ABS(sp.actual-sp.mean)) mae,
AVG(sp.actual-sp.mean) bias,
AVG(CASE WHEN sp.actual IS NULL THEN NULL WHEN sp.actual BETWEEN sp.lo AND sp.hi THEN 1.0 ELSE 0.0 END) in_range,
AVG(sp.mean) FILTER (WHERE sp.actual IS NOT NULL) avg_proj,
AVG(sp.actual) avg_actual
FROM stat_projections sp JOIN games g ON g.id=sp.game_id JOIN players p ON p.id=sp.player_id
WHERE sp.sport=:sp AND g.completed AND g.boxscore_loaded AND p.position IS NOT NULL
AND g.start_time > now() - make_interval(days => :days)
GROUP BY p.position, sp.stat
HAVING COUNT(sp.actual) > 0
"""

ACC_PLAYER_SQL = """
SELECT p.id player_id, p.full_name player, p.position pos, p.team_abbr team, sp.stat,
COUNT(sp.actual) n,
AVG(ABS(sp.actual-sp.mean)) mae,
AVG(sp.actual-sp.mean) bias,
AVG(CASE WHEN sp.actual IS NULL THEN NULL WHEN sp.actual BETWEEN sp.lo AND sp.hi THEN 1.0 ELSE 0.0 END) in_range,
AVG(sp.mean) FILTER (WHERE sp.actual IS NOT NULL) avg_proj,
AVG(sp.actual) avg_actual
FROM stat_projections sp JOIN games g ON g.id=sp.game_id JOIN players p ON p.id=sp.player_id
WHERE sp.sport=:sp AND g.completed AND g.boxscore_loaded AND sp.stat = ANY(:stats)
AND g.start_time > now() - make_interval(days => :days)
GROUP BY p.id, p.full_name, p.position, p.team_abbr, sp.stat
HAVING COUNT(sp.actual) >= 3
ORDER BY p.position, p.full_name, sp.stat
"""

def _round_rows(rows) -> list[dict]:
    out = []
    for r in rows:
        d = {}
        for k, v in dict(r).items():
            d[k] = round(float(v), 3) if isinstance(v, (float, Decimal)) else v
        out.append(d)
    return out

def win_info(L: dict | None) -> dict | None:
    """Projected winner from DraftKings' moneyline (Shin vig-removed) and projected score from spread + total."""
    if not L:
        return None
    ml_h, ml_a = L.get("ml_home"), L.get("ml_away")
    if ml_h is None or ml_a is None or ml_h == 0 or ml_a == 0:
        return None
    try:
        home, away = devig_shin([int(ml_h), int(ml_a)])
    except Exception:
        ph, pa = implied_prob(int(ml_h)), implied_prob(int(ml_a))
        home, away = ph / (ph + pa), pa / (ph + pa)
    out = {
        "home": round(home, 3),
        "away": round(away, 3),
        "pick": "home" if home >= 0.5 else "away",
    }
    if L.get("total") is not None and L.get("spread") is not None:
        out["score_home"] = round((L["total"] - L["spread"]) / 2, 1)
        out["score_away"] = round((L["total"] + L["spread"]) / 2, 1)
    return out


WINNERS_SQL = """
WITH ml AS (SELECT DISTINCT ON (o.game_id, o.side) o.game_id, o.side, o.price
            FROM odds_snapshots o JOIN games g ON g.id=o.game_id
            WHERE o.market_type='h2h' AND o.captured_at <= g.start_time AND g.completed AND g.sport=:sp
            ORDER BY o.game_id, o.side, o.captured_at DESC)
SELECT g.id, g.start_time, g.home_score, g.away_score, ht.abbr home, at.abbr away,
       (SELECT price FROM ml WHERE game_id=g.id AND side='home') ml_home,
       (SELECT price FROM ml WHERE game_id=g.id AND side='away') ml_away
FROM games g JOIN teams ht ON ht.id=g.home_team_id JOIN teams at ON at.id=g.away_team_id
WHERE g.sport=:sp AND g.completed AND g.home_score IS NOT NULL
  AND g.season_type IN (2,3) AND g.start_time > now() - interval '60 days'
ORDER BY g.start_time DESC
"""


# Every finished game (final score, who was home) so the page can show team records, home/road splits,
# strength and head-to-head history. One row per game, short keys to keep board.json small.
RESULTS_SQL = """
SELECT g.start_time d, g.season s, g.season_type st, ht.abbr h, at.abbr a,
       g.home_score hs, g.away_score as_, g.neutral_site n
FROM games g JOIN teams ht ON ht.id=g.home_team_id JOIN teams at ON at.id=g.away_team_id
WHERE g.sport=:sp AND g.completed AND g.home_score IS NOT NULL AND g.away_score IS NOT NULL
  AND g.season_type IN (2,3) AND g.start_time > now() - make_interval(days => :days)
ORDER BY g.start_time DESC
"""

# How far back finished games are kept for team records and meetings. NFL teams meet about once every season or two,
# so it keeps roughly four seasons; NBA teams meet several times a season, so two are plenty.
RESULTS_DAYS = {"NBA": 800, "NFL": 1300}


def _market_to_stat(defs: dict) -> dict:
    return {v[2]: k for k, v in defs.items() if v[2]}


def _game_lines(rows) -> dict:
    out: dict = {}
    for r in rows:
        d = out.setdefault(r["game_id"], {})
        if r["market_type"] == "totals" and r["side"] == "over":
            d["total"] = r["point"]
        elif r["market_type"] == "spreads" and r["side"] == "home":
            d["spread"] = r["point"]            # home spread: negative = home favored
        elif r["market_type"] == "h2h":
            d["ml_" + r["side"]] = r["price"]
    return out


# Per-player game logs for the click-through player page: each active player's last 5 games and their last 5 meetings
# with the team they play next. Written to docs/data/playerlogs.json and loaded only when a name is clicked.
NEXT_SQL = """
SELECT g.start_time, ht.abbr h, at.abbr a
FROM games g JOIN teams ht ON ht.id=g.home_team_id JOIN teams at ON at.id=g.away_team_id
WHERE g.sport=:sp AND NOT g.completed AND g.season_type IN (1,2,3) AND g.start_time > now() - interval '3 hours'
ORDER BY g.start_time
"""

NBA_LOGS_SQL = """
SELECT l.player_id, l.game_date d, l.team_abbr tm, l.opp_abbr opp, l.is_home h,
       l.minutes, l.pts, l.reb, l.ast, l.fg3m, l.stl, l.blk, l.tov,
       CASE WHEN l.is_home THEN g.home_score ELSE g.away_score END pf,
       CASE WHEN l.is_home THEN g.away_score ELSE g.home_score END pa
FROM nba_player_gamelogs l JOIN games g ON g.id=l.game_id
WHERE l.game_date > current_date - 800 AND g.completed AND g.season_type IN (2,3)
ORDER BY l.player_id, l.game_date DESC
"""

NFL_LOG_STATS = ["completions", "pass_attempts", "pass_yds", "pass_tds", "interceptions", "carries", "rush_yds",
                 "rush_tds", "targets", "receptions", "rec_yds", "rec_tds", "tackles", "sacks", "qb_hits",
                 "passes_defended", "def_int", "fgm", "xpm"]
NFL_LOGS_SQL = """
SELECT l.player_id, l.game_date d, l.team_abbr tm, l.opp_abbr opp, (ht.abbr = l.team_abbr) h, %s,
       CASE WHEN ht.abbr = l.team_abbr THEN g.home_score ELSE g.away_score END pf,
       CASE WHEN ht.abbr = l.team_abbr THEN g.away_score ELSE g.home_score END pa
FROM nfl_player_games l JOIN games g ON g.id=l.game_id JOIN teams ht ON ht.id=g.home_team_id
WHERE l.game_date > current_date - 800 AND g.completed AND g.season_type IN (2,3)
ORDER BY l.player_id, l.game_date DESC
""" % ", ".join("l." + k for k in NFL_LOG_STATS)

NBA_LOG_STATS = ["minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]


def _log_row(r: dict, sp: str) -> dict:
    if sp == "NBA":
        st = {k: round(float(r[k] or 0), 1) for k in NBA_LOG_STATS}
        st["pra"] = round(st["pts"] + st["reb"] + st["ast"], 1)
    else:                                              # NFL: keep only the stats that are not zero
        st = {k: round(float(r[k]), 1) for k in NFL_LOG_STATS if r[k]}
    return {"d": str(r["d"]), "o": r["opp"], "h": 1 if r["h"] else 0, "pf": r["pf"], "pa": r["pa"], "s": st}


PAST = Path(__file__).resolve().parent.parent / "data" / "past_meetings.json.gz"


def load_past() -> dict:
    """Older-season matchups (scripts/build_past_meetings.py). Display only; the page still works without the file."""
    try:
        return json.loads(gzip.decompress(PAST.read_bytes()))
    except Exception as e:
        log.warning("past meetings file skipped: %s", e)
        return {"since": {}, "sports": {}}


def last_meetings(g: list[dict], opponents: list[str], past: dict, sp: str) -> dict:
    """{opponent: the last 2 games he actually played against them}. `g` is the database's games, newest first;
    `past` holds {opponent: rows} from the seasons before the database starts."""
    out = {}
    for o in dict.fromkeys(opponents):
        rows = [_log_row(x, sp) for x in g if x["opp"] == o and (sp != "NBA" or (x["minutes"] or 0) > 0)][:2]
        oldest = rows[-1]["d"] if rows else "9999"
        rows += [x for x in past.get(o, []) if x["d"] < oldest]
        if rows:
            out[o] = rows[:2]
    return out


async def build_playerlogs(s) -> dict:
    past = load_past()
    out: dict = {"generated_at": datetime.now(timezone.utc).isoformat(), "since": past["since"], "sports": {}}
    cutoff = (datetime.now(timezone.utc) - timedelta(days=120)).date().isoformat()
    for sp, sql in (("NBA", NBA_LOGS_SQL), ("NFL", NFL_LOGS_SQL)):
        nxt: dict = {}
        opps: dict[str, list[str]] = {}               # every opponent on the board (next 8 days), not just the next one
        horizon = datetime.now(timezone.utc) + timedelta(days=8)
        for r in (await s.execute(text(NEXT_SQL), {"sp": sp})).mappings().all():
            if r["start_time"] < horizon:
                opps.setdefault(r["h"], []).append(r["a"])
                opps.setdefault(r["a"], []).append(r["h"])
            nxt.setdefault(r["h"], {"o": r["a"], "h": 1, "d": r["start_time"].isoformat()})
            nxt.setdefault(r["a"], {"o": r["h"], "h": 0, "d": r["start_time"].isoformat()})
        by: dict = {}
        for r in (await s.execute(text(sql))).mappings().all():
            by.setdefault(r["player_id"], []).append(dict(r))
        ids = [pid for pid, g in by.items() if str(g[0]["d"]) >= cutoff]
        info = {r["id"]: r for r in (await s.execute(
            text("SELECT id, espn_id, full_name, position, team_abbr FROM players WHERE sport=:sp AND id = ANY(:ids)"),
            {"sp": sp, "ids": ids})).mappings().all()}
        res: dict = {}
        for pid in ids:
            g = by[pid]
            if pid not in info:
                continue
            tm = g[0]["tm"]
            nx = nxt.get(tm)
            res[str(pid)] = {
                "n": info[pid]["full_name"], "t": tm, "p": info[pid]["position"], "nx": nx,
                "l5": [_log_row(x, sp) for x in g[:5]],
                "vs": [_log_row(x, sp) for x in g if nx and x["opp"] == nx["o"]][:5],
            }
            mt = last_meetings(g, opps.get(info[pid]["team_abbr"], []),
                               past["sports"].get(sp, {}).get(info[pid]["espn_id"], {}), sp)
            if mt:
                res[str(pid)]["mt"] = mt
        out["sports"][sp] = res
    return out


async def _attach_risk(s, sp: str, games: list[dict], inj: list[dict]) -> None:
    """Adds g['risk'] (injury-driven flags + upset watch) and g['news'] (recent ESPN headlines) to every upcoming game."""
    by_team: dict[str, list[dict]] = {}
    for i in inj:
        by_team.setdefault(i["team"], []).append(i)
    teams = {r["abbr"]: r["espn_id"] for r in (await s.execute(
        text("SELECT abbr, espn_id FROM teams WHERE sport=:sp"), {"sp": sp})).mappings().all()}
    starters: dict[str, int] = {}
    if sp == "NFL":                                   # starting QB = most pass attempts over the last 6 weeks
        rows = (await s.execute(text(
            "SELECT team_abbr t, player_id pid, SUM(pass_attempts) a FROM nfl_player_games "
            "WHERE game_date > current_date - 45 GROUP BY team_abbr, player_id HAVING SUM(pass_attempts) > 0 "
            "ORDER BY team_abbr, SUM(pass_attempts) DESC"))).mappings().all()
        for r in rows:
            starters.setdefault(r["t"], r["pid"])
    news_cache: dict[str, list[dict]] = {}

    async def news(abbr: str) -> list[dict]:
        if abbr not in news_cache:
            news_cache[abbr] = []
            tid = teams.get(abbr)
            if tid:
                try:
                    body, _ = await http().get(
                        f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sp]}/news",
                        params={"team": tid, "limit": 25}, cache_ttl=900)
                    news_cache[abbr] = pick_news(body.get("articles", []), abbr)
                except Exception as e:
                    log.info("news fetch failed for %s: %s", abbr, e)
        return news_cache[abbr]

    for g in games:
        g["risk"] = game_risk(sp, g, by_team, starters)
        g["news"] = (await news(g["away"])) + (await news(g["home"]))


async def export() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    board: dict = {"generated_at": datetime.now(timezone.utc).isoformat(), "sports": {}}
    async with session_scope() as s:
        # Honesty shrink: the raw model chance has run ~8 pts hotter than results, so every chance shown on the page
        # is pulled back toward the odds-implied chance by a factor fitted on the graded picks (stored raw in the DB).
        graded_rows: list[dict] = []
        shrink = DEFAULT_SHRINK
        try:
            graded_rows = [dict(r) for r in (await s.execute(text(PICKS_GRADED_SQL))).mappings().all()]
            fit_rows = [r for r in graded_rows if r["result"] in ("win", "loss") and r.get("edge") is not None]
            shrink = fit_shrink(
                [float(r["model_prob"]) for r in fit_rows],
                [float(r["model_prob"]) - float(r["edge"]) for r in fit_rows],
                [1 if r["result"] == "win" else 0 for r in fit_rows],
            )
            log.info("honesty shrink %.2f fitted on %d graded picks", shrink, len(fit_rows))
        except Exception as e:                         # never block the board
            log.warning("shrink fit skipped, using default: %s", e)

        def honest(model_prob, edge):
            """Calibrated chance and edge from the raw pair (reference chance = model chance - edge)."""
            m = float(model_prob)
            ref = m - float(edge or 0.0)
            p = apply_shrink(m, ref, shrink)
            return round(p, 3), round(p - ref, 4)

        for sp, defs in (("NBA", NBA_STATS), ("NFL", NFL_STATS)):
            games = [dict(r) for r in (await s.execute(text(GAMES_SQL), {"sp": sp})).mappings().all()]
            inj = [dict(r) for r in (await s.execute(text(INJ_SQL), {"sp": sp})).mappings().all()]
            status = {i["player_id"]: i for i in inj if i["player_id"]}
            players: dict[tuple, dict] = {}
            try:
                gl = _game_lines((await s.execute(text(GAME_LINES_SQL), {"sp": sp})).mappings().all())
                for g in games:
                    g["lines"] = gl.get(g["id"])
                    g["win"] = win_info(g["lines"])
            except Exception as e:                     # odds are a bonus: never block the board
                log.warning("game lines skipped: %s", e)
            try:
                await _attach_risk(s, sp, games, inj)
            except Exception as e:                     # risk flags and news are a bonus: never block the board
                log.warning("risk/news skipped for %s: %s", sp, e)

            lines: dict[tuple, dict] = {}
            try:
                m2s = _market_to_stat(defs)
                for r in (await s.execute(text(LINES_SQL), {"sp": sp})).mappings().all():
                    st_ = m2s.get(r["market_key"])
                    if not st_:
                        continue
                    slot = lines.setdefault((r["game_id"], r["player_id"]), {}).setdefault(st_, {"l": r["line"]})
                    if r["line"] != slot["l"]:
                        continue
                    k = "o" if r["side"] == "Over" else "u"
                    slot[k] = r["price"]
                    slot["p" + k] = honest(r["model_prob"], r["edge"])[0]
                    slot["est"] = int(bool(r["price_estimated"])) or slot.get("est", 0)
            except Exception as e:
                log.warning("prop lines skipped: %s", e)

            for r in (await s.execute(text(PROJ_SQL), {"sp": sp, "use_adj": _adjusted_on()})).mappings().all():
                key = (r["game_id"], r["player_id"])
                if (status.get(r["player_id"]) or {}).get("status") in UNAVAILABLE:
                    continue
                if key not in players:
                    st = status.get(r["player_id"])
                    players[key] = dict(
                        g=r["game_id"], id=r["player_id"], name=r["full_name"],
                        pos=r["position"], team=r["team_abbr"], img=r["headshot"],
                        n=r["sample"], status=st and st["status"], injury=st and st["injury"], s={},
                    )
                players[key]["s"][r["stat"]] = [
                    r["mean"], r["lo"], r["hi"], int(bool(r["anchored"])), r["last5"], r["season_avg"],
                    # 7th slot: the unadjusted mean, only when injuries to teammates moved this number by 3% or more
                    r["orig_mean"] if r["adj_factor"] is not None and abs(r["adj_factor"] - 1.0) >= 0.03 else None,
                ]
            for key, ln in lines.items():
                if key in players:
                    players[key]["ln"] = ln

            acc, cover = {}, {}
            # NFL box scores also list linemen/long snappers; only count positions we project.
            box, pf = (
                ("nba_player_gamelogs", "AND minutes > 0")
                if sp == "NBA"
                else (
                    "nfl_player_games",
                    "AND player_id IN (SELECT id FROM players WHERE sport='NFL' AND "
                    "position IN ('QB','RB','FB','WR','TE','PK','K','LB','CB','S','DT','DE','DB','NT','OLB','ILB','MLB','SS','FS'))",
                )
            )
            for label, days in (("7d", 7), ("30d", 30), ("season", 400)):
                acc[label] = {
                    r["stat"]: dict(r)
                    for r in (await s.execute(text(ACC_SQL), {"sp": sp, "days": days})).mappings().all()
                }
                cover[label] = dict(
                    (await s.execute(text(COVER_SQL.format(box=box, played_filter=pf)), {"sp": sp, "days": days}))
                    .mappings()
                    .one()
                )
            key_stats = (
                ["pts", "reb", "ast", "pra"]
                if sp == "NBA"
                else ["pass_yds", "rush_yds", "rec_yds", "receptions", "tackles", "sacks"]
            )
            recent = [
                dict(r)
                for r in (await s.execute(text(RECENT_SQL), {"sp": sp, "stats": key_stats})).mappings().all()
            ]
            board["sports"][sp] = jsonable({
                "labels": {k: v[0] for k, v in defs.items()} | ({"td_prob": "TD %"} if sp == "NFL" else {}),
                "games": games,
                "players": list(players.values()),
                "injuries": inj,
                "accuracy": acc,
                "coverage": cover,
                "recent": recent,
            })

        try:
            summ = [dict(r) for r in (await s.execute(text(PICKS_SUMMARY_SQL))).mappings().all()]
            leans = [dict(r) for r in (await s.execute(text(LEANS_SQL))).mappings().all()]
            for L in leans:                            # show the honest chance and edge; the ledger keeps the raw ones
                L["model_prob_raw"], L["edge_raw"] = L["model_prob"], L["edge"]
                L["model_prob"], L["edge"] = honest(L["model_prob"], L["edge"])
            recent = [dict(r) for r in (await s.execute(text(PICKS_RECENT_SQL))).mappings().all()]
            for R in recent:
                R["model_prob_raw"] = R["model_prob"]
                R["model_prob"] = honest(R["model_prob"], R.get("edge"))[0]
            try:
                fresh = {r["sport"]: dict(r) for r in (await s.execute(text(PICKS_FRESH_SQL))).mappings().all()}
            except Exception as e:                     # freshness stats are a bonus: never block the record
                log.warning("freshness stats skipped: %s", e)
                await s.rollback()
                fresh = {}
            for sm in summ:
                sm.update({k: v for k, v in fresh.get(sm["sport"], {}).items() if k != "sport"})
            for sm in summ:                            # average honest chance for graded picks, per sport
                rows_ = [r for r in graded_rows if r["sport"] == sm["sport"] and r["result"] in ("win", "loss")]
                sm["avg_model_prob_raw"] = sm["avg_model_prob"]
                if rows_:
                    sm["avg_model_prob"] = sum(honest(r["model_prob"], r["edge"])[0] for r in rows_) / len(rows_)
            sides = side_record([dict(r) for r in (await s.execute(text(PICKS_SIDE_SQL))).mappings().all()])
            board["record"] = jsonable({
                "summary": summ,
                "recent": recent,
                "leans": leans,
                "shrink": shrink,
                "sides": sides,
                "breakdown": breakdown([
                    {**r, "model_prob": honest(r["model_prob"], r.get("edge"))[0]} for r in graded_rows
                ]),
            })
        except Exception as e:
            log.warning("picks record skipped: %s", e)

        try:
            for sp in ("NBA", "NFL"):
                rows = [dict(r) for r in (await s.execute(text(WINNERS_SQL), {"sp": sp})).mappings().all()]
                graded = []
                for r in rows:
                    w = win_info({"ml_home": r["ml_home"], "ml_away": r["ml_away"]})
                    if not w or r["home_score"] == r["away_score"]:
                        continue
                    won = "home" if r["home_score"] > r["away_score"] else "away"
                    graded.append({
                        "date": r["start_time"], "home": r["home"], "away": r["away"],
                        "hs": r["home_score"], "as": r["away_score"],
                        "pick": r[w["pick"]], "prob": w[w["pick"]], "ok": w["pick"] == won,
                    })
                now_dt = datetime.now(timezone.utc)
                last7 = [g for g in graded if g["date"] > now_dt - timedelta(days=7)]
                board["sports"][sp]["winners"] = jsonable({
                    "n": len(graded),
                    "correct": sum(g["ok"] for g in graded),
                    "n7": len(last7),
                    "correct7": sum(g["ok"] for g in last7),
                    "n24h": sum(1 for g in graded if g["date"] > now_dt - timedelta(hours=24)),
                    "last_game": graded[0]["date"] if graded else None,
                    "avg_prob": (sum(g["prob"] for g in graded) / len(graded)) if graded else None,
                    "recent": graded[:25],
                })
        except Exception as e:
            log.warning("winner record skipped: %s", e)

        try:
            for sp in ("NBA", "NFL"):
                rows = [dict(r) for r in (await s.execute(text(RESULTS_SQL), {"sp": sp, "days": RESULTS_DAYS.get(sp, 800)})).mappings().all()]
                board["sports"][sp]["results"] = jsonable(rows)
        except Exception as e:                         # team history is a bonus: never block the board
            log.warning("team results skipped: %s", e)
            await s.rollback()

        try:
            acc_out: dict = {"generated_at": board["generated_at"], "sports": {}}
            for sp, stats in (
                ("NBA", ["pts", "reb", "ast", "pra"]),
                ("NFL", ["pass_yds", "rush_yds", "rec_yds", "receptions", "tackles", "sacks"]),
            ):
                pos_by_window = {}
                for label, days in (("7d", 7), ("30d", 30), ("season", 400)):
                    pos_by_window[label] = _round_rows(
                        (await s.execute(text(ACC_POS_SQL), {"sp": sp, "days": days})).mappings().all()
                    )
                player_rows = _round_rows(
                    (await s.execute(text(ACC_PLAYER_SQL), {"sp": sp, "days": 400, "stats": stats})).mappings().all()
                )
                acc_out["sports"][sp] = {"positions": pos_by_window, "players": player_rows}
            (OUT / "accuracy.json").write_text(json.dumps(acc_out, separators=(",", ":"), default=str))
        except Exception as e:  # accuracy history is a bonus: never block the board
            log.warning("accuracy history skipped: %s", e)
            await s.rollback()

        try:
            (OUT / "playerlogs.json").write_text(json.dumps(await build_playerlogs(s), separators=(",", ":"), default=str))
        except Exception as e:  # player game logs are a bonus: never block the board
            log.warning("player game logs skipped: %s", e)
            await s.rollback()

        board["last_runs"] = jsonable([
            dict(r)
            for r in (
                await s.execute(
                    text("""SELECT DISTINCT ON (job) job, finished_at, ok, rows
                            FROM ingest_runs ORDER BY job, started_at DESC""")
                )
            ).mappings().all()
        ])

    path = OUT / "board.json"
    path.write_text(json.dumps(board, separators=(",", ":"), default=str))
    return path

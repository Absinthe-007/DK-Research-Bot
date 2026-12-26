"""
Projection pipeline: (game, player, market) -> fitted outcome distribution + audit trail.

  NBA:  mean = EWMA(per-minute rate) x projected minutes x opp factor x pace factor x usage shift
  NFL:  mean = EWMA(per-game stat)   x opp (defense-vs-position) factor x weather factor
  sd   : Law of total variance (NBA rate + minutes variance) or recency-weighted sample sd (NFL),
         shrunk toward league-typical CV and floored to prevent over-confident tails on alt lines.

Every factor lands in `inputs`, so each probability shown on the dashboard is explainable.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.reference import MARKET_INDEX
from app.engine import baselines as B
from app.engine.distributions import (
    PropDistribution,
    blend_with_history,
    empirical_hit_rate,
    fit,
    prob_over_under,
)

log = logging.getLogger(__name__)
MODEL_VERSION = "v2.6"
LOOKBACK = 25
MIN_GAMES = 5

NBA_COLS = {"pts", "reb", "ast", "fg3m", "stl", "blk", "tov"}
NFL_COLS = {
    "completions", "pass_attempts", "pass_yds", "pass_tds", "interceptions",
    "carries", "rush_yds", "rush_tds", "targets", "receptions", "rec_yds", "rec_tds",
}

NFL_POS_EQUIV = {
    "QB": ("QB",),
    "RB": ("RB", "FB", "HB"),
    "FB": ("RB", "FB", "HB"),
    "WR": ("WR",),
    "TE": ("TE",),
}


def stat_sql(expr: str, allowed: set[str], alias: str = "") -> str:
    """'pts+reb+ast' -> '(COALESCE(g.pts,0)+...)'. Whitelisted - never interpolates user input."""
    parts = expr.split("+")
    if not all(re.fullmatch(r"[a-z0-9_]+", p) and p in allowed for p in parts):
        raise ValueError(f"bad stat expr {expr}")
    pre = f"{alias}." if alias else ""
    return "(" + "+".join(f"COALESCE({pre}{p},0)" for p in parts) + ")"


def _f(v):
    return None if v is None else float(v)


_CV_CACHE: dict[tuple, float] = {}


async def league_cv(s: AsyncSession, sport: str, col: str, position: str | None = None) -> float:
    """League-typical coefficient of variation for this stat (players with >= 10 games).
    Individual sample sds from ~15 games are noisy and frequently too small, which makes
    tail probabilities (alt lines!) wildly over-confident; we shrink each player's sd toward this."""
    pos_group = NFL_POS_EQUIV.get(position or "WR", (position or "WR",))
    key = (sport, col, pos_group if sport != "NBA" else None)
    if key not in _CV_CACHE:
        if sport == "NBA":
            sql = f"""SELECT AVG(sd/NULLIF(mu,0)) FROM (
                        SELECT STDDEV({col}) sd, AVG({col}) mu FROM nba_player_gamelogs g
                        WHERE g.minutes >= 15 GROUP BY player_id
                        HAVING COUNT(*) >= 10 AND AVG({col}) >= 1) x"""
            params = {}
        else:
            sql = f"""SELECT AVG(sd/NULLIF(mu,0)) FROM (
                        SELECT STDDEV({col}) sd, AVG({col}) mu
                        FROM nfl_player_games w
                        LEFT JOIN players p ON p.id = w.player_id
                        WHERE COALESCE(NULLIF(w.position,''), p.position) = ANY(:pos)
                        GROUP BY w.player_id
                        HAVING COUNT(*) >= 6 AND AVG({col}) >= 1) x"""
            params = {"pos": list(pos_group)}
        v = (await s.execute(text(sql), params)).scalar()
        _CV_CACHE[key] = float(v) if v else 0.5
    return _CV_CACHE[key]


def shrink_sd(sd_player: float, n: int, mean: float, cv_league: float, k: float = 10.0) -> float:
    """Pool variances: n games of the player's own spread vs k pseudo-games at the league CV."""
    sd_player = 0.0 if sd_player != sd_player else sd_player   # NaN-safe
    return ((n * sd_player**2 + k * (cv_league * mean) ** 2) / (n + k)) ** 0.5


@dataclass
class Projection:
    player_id: int
    game_id: int
    market_key: str
    dist: PropDistribution
    mean: float
    std: float
    sample_size: int
    history: np.ndarray
    weights: np.ndarray
    inputs: dict
    flags: list[str] = field(default_factory=list)

    def probs(self, line: float | None, blend: bool = True) -> dict:
        over, under, push = prob_over_under(self.dist, line)
        out = {"model_over": over, "model_under": under, "push": push}
        if blend and len(self.history) >= MIN_GAMES and line is not None:
            # Adjust historical observations for tonight's context shift (minutes/usage/weather/opp)
            # so raw past box scores don't fight legitimate role or environment changes.
            raw_mu = float(np.average(self.history, weights=self.weights)) if len(self.weights) == len(self.history) else float(np.mean(self.history))
            if raw_mu > 0.5 and self.mean > 0:
                ctx_ratio = np.clip(self.mean / raw_mu, 0.70, 1.40)
                adj_history = self.history * ctx_ratio
            else:
                adj_history = self.history
            hr, n_eff = empirical_hit_rate(adj_history, line, self.weights)
            act = 1 - push
            over_c = blend_with_history(over / act if act else 0.5, hr, n_eff)
            out.update(hist_over_rate=hr, hist_n_eff=n_eff, over=over_c * act, under=(1 - over_c) * act)
        else:
            out.update(over=over, under=under)
        # Did-not-play mixture: DK voids the prop when the player sits, so scale actioned mass by p_active.
        pa = float(self.inputs.get("p_active", 1.0) or 1.0)
        pa = min(1.0, max(0.0, pa))
        if pa < 0.999:
            out["over"] = float(out["over"]) * pa
            out["under"] = float(out["under"]) * pa
            out["push"] = float(out["push"]) * pa
            out["void"] = 1.0 - pa
        else:
            out["void"] = 0.0
        return out


async def _game_ctx(s: AsyncSession, game_id: int, player_id: int) -> dict:
    row = (await s.execute(text("""
        SELECT g.id, g.sport, g.season, g.start_time, ht.abbr AS home, at.abbr AS away,
               p.team_abbr, p.position, p.full_name,
               COALESCE(v.indoor, false) AS indoor, v.altitude_ft
        FROM games g
        JOIN teams ht ON ht.id=g.home_team_id
        JOIN teams at ON at.id=g.away_team_id
        JOIN players p ON p.id=:pid
        LEFT JOIN venues v ON v.id=g.venue_id
        WHERE g.id=:gid"""), {"gid": game_id, "pid": player_id})).mappings().first()
    if not row:
        raise LookupError("game/player not found")
    ctx = dict(row)
    if ctx["team_abbr"] not in (ctx["home"], ctx["away"]):
        raise LookupError(f"{ctx['full_name']} ({ctx['team_abbr']}) not on either team")
    ctx["opp"] = ctx["away"] if ctx["team_abbr"] == ctx["home"] else ctx["home"]
    return ctx


async def latest_weather(s: AsyncSession, game_id: int) -> dict | None:
    r = (await s.execute(text("""
        SELECT temp_f, wind_mph, wind_gust_mph, precip_prob, precip_in,
               short_forecast, source, captured_at
        FROM weather_forecasts WHERE game_id=:g ORDER BY captured_at DESC LIMIT 1"""),
        {"g": game_id})).mappings().first()
    return dict(r) if r else None


async def latest_injury(s: AsyncSession, player_id: int, ref_time=None) -> dict | None:
    r = (await s.execute(text("""
        SELECT status, injury, comment, captured_at
        FROM injury_reports
        WHERE player_id=:p
          AND captured_at > LEAST(now(), COALESCE(:ref, now())) - interval '36 hours'
          AND captured_at <= LEAST(now(), COALESCE(:ref, now()))
        ORDER BY captured_at DESC LIMIT 1"""),
        {"p": player_id, "ref": ref_time})).mappings().first()
    return dict(r) if r else None


async def team_rest(s: AsyncSession, game_id: int, team_abbr: str) -> dict | None:
    r = (await s.execute(text("""
        SELECT tr.* FROM team_rest tr JOIN teams t ON t.id=tr.team_id
        WHERE tr.game_id=:g AND t.abbr=:a"""),
        {"g": game_id, "a": team_abbr})).mappings().first()
    return dict(r) if r else None


# ---------------------------------------------------------------------------
# NBA
# ---------------------------------------------------------------------------
async def _nba(s: AsyncSession, ctx: dict, player_id: int, expr: str, family: str) -> Projection:
    col = stat_sql(expr, NBA_COLS, "g")
    hist = (await s.execute(text(f"""
        SELECT g.game_id, g.game_date, g.minutes, COALESCE(g.starter, false) AS starter, {col} AS v
        FROM nba_player_gamelogs g
        WHERE g.player_id=:p AND g.minutes > 0 AND g.game_date < :d
        ORDER BY g.game_date DESC LIMIT :n"""),
        {"p": player_id, "n": LOOKBACK, "d": ctx["start_time"].date()})).all()[::-1]     # oldest -> newest
    if len(hist) < MIN_GAMES:
        raise ValueError(f"only {len(hist)} games of history")

    mins = np.array([h.minutes for h in hist], float)
    vals = np.array([h.v for h in hist], float)
    starters = np.array([bool(h.starter) for h in hist], bool)
    flags: list[str] = []

    # per-minute rate x minutes decouples role (minutes) from efficiency (rate)
    rate_mu, sd_rate = B.ewm_mean_std(vals / mins)

    live_starter = None
    try:
        from app.engine.adjust import live_lineup_overrides
        live = await live_lineup_overrides(s, ctx["start_time"])
        info = live.get(player_id)
        if info:
            if info.get("status") == "Out":
                raise ValueError("live lineup INACTIVE/Out - no projection tonight")
            live_starter = info.get("starter")
    except ValueError:
        raise
    except Exception as e:  # lineup table may be empty on a fresh DB
        log.debug("live lineup override skipped: %s", e)

    min_mu, sd_min_raw, min_flags = B.rotation_minutes(mins, starters, live_starter=live_starter)
    flags += min_flags
    rot_mins = mins[mins >= 8.0] if (mins >= 8.0).sum() >= MIN_GAMES else mins

    # Returning from long absence / role shock vs season minutes
    try:
        dates = [h.game_date for h in hist]
        gap = (ctx["start_time"].date() - dates[-1]).days if dates else None
        ramp, ramp_flags = B.injury_return_ramp(rot_mins, gap_days=float(gap) if gap is not None else None)
        flags += ramp_flags
        min_mu *= ramp
        season_logs = (await s.execute(text("""
            SELECT AVG(minutes) FROM nba_player_gamelogs
            WHERE player_id=:p AND season=:season AND minutes >= 8"""),
            {"p": player_id, "season": ctx["season"]})).scalar()
        shock, shock_flags = B.role_shock_minutes(float(np.mean(rot_mins[-5:])), float(season_logs) if season_logs else None)
        flags += shock_flags
        min_mu *= shock
    except Exception as e:
        log.debug("return/role minutes skipped: %s", e)

    rest = await team_rest(s, ctx["id"], ctx["team_abbr"]) or {}
    m_fac, f = B.nba_minutes_factor(rest.get("is_b2b", False), rest.get("is_3in4", False))
    flags += f

    # Blowout haircut from the latest DK spread for this side (if available)
    try:
        spr = (await s.execute(text("""
            SELECT side, point FROM odds_snapshots
            WHERE game_id=:g AND market_type='spreads' AND captured_at <= :t
            ORDER BY captured_at DESC LIMIT 4"""),
            {"g": ctx["id"], "t": ctx["start_time"]})).mappings().all()
        by_side = {r["side"]: r["point"] for r in spr if r["point"] is not None}
        home_spr = by_side.get("home")
        if home_spr is not None:
            side_spr = float(home_spr) if ctx["team_abbr"] == ctx["home"] else -float(home_spr)
            blow = B.blowout_minutes_factor(min_mu, side_spr)
            if abs(blow - 1.0) >= 0.005:
                m_fac *= blow
                flags.append(f"BLOWOUT MINUTES x{blow:.3f} (spread {side_spr:+.1f})")
    except Exception as e:
        log.debug("blowout minutes skipped: %s", e)

    # opponent: stat allowed per team-game vs league average (with 120-day fallback early in season)
    opp = (await s.execute(text(f"""
        WITH per_game AS (
            SELECT g.opp_abbr, g.game_id, SUM({col}) AS v
            FROM nba_player_gamelogs g
            WHERE g.season=:season OR g.game_date > CAST(:d AS date) - 120
            GROUP BY 1,2
        )
        SELECT AVG(v) FILTER (WHERE opp_abbr=:opp) AS opp_pg,
               COUNT(*) FILTER (WHERE opp_abbr=:opp) AS n,
               AVG(v) AS lg FROM per_game"""),
        {"season": ctx["season"], "opp": ctx["opp"], "d": ctx["start_time"].date()})).first()
    o_fac = B.opponent_factor(float(opp.opp_pg or 0), float(opp.lg or 0), int(opp.n or 0))
    try:
        from app.engine import matchup as MU
        pos_f, pos_flag = MU.nba_pos_defense_factor(float(opp.opp_pg or 0), float(opp.lg or 0), int(opp.n or 0))
        if pos_flag:
            # Blend positional signal lightly on top of the already-shrunk team factor
            o_fac = 0.5 * o_fac + 0.5 * pos_f
            flags.append(pos_flag)
    except Exception as e:
        log.debug("NBA pos matchup skipped: %s", e)

    # pace: possessions ~ FGA + 0.44*FTA - OREB + TOV, from our own box scores
    pace = (await s.execute(text("""
        WITH tp AS (
            SELECT team_abbr, game_id, SUM(fga + 0.44*fta - oreb + tov) poss
            FROM nba_player_gamelogs
            WHERE season=:season OR game_date > CAST(:d AS date) - 120
            GROUP BY 1,2
        )
        SELECT AVG(poss) FILTER (WHERE team_abbr=:tm) tp,
               AVG(poss) FILTER (WHERE team_abbr=:opp) op,
               AVG(poss) lg FROM tp"""),
        {"season": ctx["season"], "tm": ctx["team_abbr"], "opp": ctx["opp"], "d": ctx["start_time"].date()})).first()
    lg_p = _f(pace.lg) or 100.0
    tm_p = _f(pace.tp) or lg_p
    op_p = _f(pace.op) or lg_p
    # pace is partly captured by the opponent factor already -> apply half the deviation
    p_fac = 1 + 0.5 * (B.nba_pace_factor(tm_p, op_p, lg_p) - 1)

    wwf_rate, wwf_min, usage_note, mate_games = await _nba_usage_shift(s, ctx, player_id, col)
    u_fac = 1.0
    from app.engine.adjust import adjusted_enabled   # same switch as the adjustment layer (on by default; ADJUSTED_PROJECTIONS=0 kills)
    if usage_note and adjusted_enabled():
        # Avoid double counting: if recent games were ALREADY played without the teammate, the
        # EWMA baseline has partly absorbed the shift.
        w_hist = B.ewm_weights(len(hist))
        absent = np.array([h.game_id not in mate_games for h in hist], float)
        share = float(np.sum(w_hist * absent) / np.sum(w_hist))
        u_fac = wwf_rate / ((1 - share) + share * wwf_rate)
        min_u_fac = min(1.20, max(0.95, wwf_min / ((1 - share) + share * wwf_min)))
        m_fac *= min_u_fac
        flags.append(f"{usage_note}; baseline already {share:.0%} without him -> rate {u_fac:.3f}x, min {min_u_fac:.3f}x")

    proj_min = min(40.0, min_mu * m_fac)
    eff_rate = rate_mu * o_fac * p_fac * u_fac
    mean = max(0.01, eff_rate * proj_min)

    w = B.ewm_weights(len(vals))
    cv = await league_cv(s, "NBA", col)
    cv_min = 0.18
    sd_min = shrink_sd(sd_min_raw if sd_min_raw == sd_min_raw else 0.0, len(rot_mins), proj_min, cv_min, k=10.0)
    sd_rate_clean = 0.0 if sd_rate != sd_rate else sd_rate
    # Law of total variance: Var(Rate * Min) = E[Min]^2 * Var(Rate) + E[Rate]^2 * Var(Min)
    sd_player = ((proj_min ** 2) * (sd_rate_clean ** 2) + (eff_rate ** 2) * (sd_min ** 2)) ** 0.5
    sd = max(shrink_sd(sd_player, len(vals), mean, cv), 0.6 * mean**0.5, 0.3)

    return Projection(
        player_id, ctx["id"], "", fit(family, mean, sd), mean, sd, len(vals), vals, w,
        dict(rate_per_min=rate_mu, proj_minutes=proj_min, minutes_factor=m_fac,
             opp_factor=o_fac, opp_allowed_pg=_f(opp.opp_pg), league_allowed_pg=_f(opp.lg),
             pace_factor=p_fac, usage_factor=u_fac, sd_player=sd_player, league_cv=cv,
             rest=rest and {k: rest[k] for k in ("days_rest", "is_b2b", "is_3in4")}),
        flags,
    )


async def _nba_usage_shift(
    s: AsyncSession, ctx: dict, player_id: int, col: str
) -> tuple[float, float, str | None, set]:
    """If a 24+ mpg teammate is OUT/DOUBTFUL tonight, compare this player's per-minute production
    and rotation minutes in games that teammate missed vs played. Uses the single biggest absence."""
    out = (await s.execute(text("""
        WITH inj AS (
            SELECT DISTINCT ON (player_id) player_id, status
            FROM injury_reports
            WHERE sport='NBA' AND player_id IS NOT NULL
              AND captured_at > LEAST(now(), :ref) - interval '36 hours'
              AND captured_at <= LEAST(now(), :ref)
            ORDER BY player_id, captured_at DESC
        )
        SELECT p.id, p.full_name, AVG(g.minutes) AS mpg
        FROM inj
        JOIN players p ON p.id=inj.player_id
        JOIN nba_player_gamelogs g ON g.player_id=p.id
             AND (g.season=:season OR g.game_date > CAST(:d AS date) - 120)
             AND g.minutes >= 12
        WHERE inj.status IN ('Out','Doubtful') AND p.team_abbr=:tm AND p.id<>:pid
        GROUP BY p.id, p.full_name HAVING AVG(g.minutes) >= 24
        ORDER BY mpg DESC LIMIT 1"""),
        {"season": ctx["season"], "tm": ctx["team_abbr"], "pid": player_id,
         "ref": ctx["start_time"], "d": ctx["start_time"].date()})).first()
    if not out:
        return 1.0, 1.0, None, set()

    r = (await s.execute(text(f"""
        WITH mine AS (
            SELECT g.game_id, g.minutes, {col} AS v
            FROM nba_player_gamelogs g
            WHERE g.player_id=:pid
              AND (g.season=:season OR g.game_date > CAST(:d AS date) - 120)
              AND g.minutes > 0 AND g.game_date < :d
        ),
        his AS (
            SELECT game_id FROM nba_player_gamelogs
            WHERE player_id=:tid
              AND (season=:season OR game_date > CAST(:d AS date) - 120)
              AND minutes >= 10 AND game_date < :d
        )
        SELECT SUM(v) FILTER (WHERE h.game_id IS NOT NULL) / NULLIF(SUM(minutes) FILTER (WHERE h.game_id IS NOT NULL),0) AS rw,
               AVG(minutes) FILTER (WHERE h.game_id IS NOT NULL) AS mw,
               COUNT(*) FILTER (WHERE h.game_id IS NOT NULL) AS nw,
               SUM(v) FILTER (WHERE h.game_id IS NULL) / NULLIF(SUM(minutes) FILTER (WHERE h.game_id IS NULL),0) AS rwo,
               AVG(minutes) FILTER (WHERE h.game_id IS NULL) AS mwo,
               COUNT(*) FILTER (WHERE h.game_id IS NULL) AS nwo
        FROM mine m LEFT JOIN his h USING (game_id)"""),
        {"pid": player_id, "tid": out.id, "season": ctx["season"], "d": ctx["start_time"].date()})).first()

    fac_rate = B.with_without_factor(float(r.rw or 0), int(r.nw or 0), float(r.rwo or 0), int(r.nwo or 0))
    fac_min = B.with_without_factor(float(r.mw or 0), int(r.nw or 0), float(r.mwo or 0), int(r.nwo or 0))
    mate_games = set((await s.execute(text(
        "SELECT game_id FROM nba_player_gamelogs WHERE player_id=:t AND minutes >= 10 AND game_date < :d"),
        {"t": out.id, "d": ctx["start_time"].date()})).scalars())
    return (
        fac_rate,
        fac_min,
        f"TEAMMATE OUT: {out.full_name} ({out.mpg:.0f} mpg) -> rate factor {fac_rate:.3f}, min factor {fac_min:.3f} (n_without={r.nwo})",
        mate_games,
    )


# ---------------------------------------------------------------------------
# NFL
# ---------------------------------------------------------------------------
async def _nfl(
    s: AsyncSession, ctx: dict, player_id: int, expr: str, family: str, market_key: str
) -> Projection:
    col = stat_sql(expr, NFL_COLS, "w")
    hist = (await s.execute(text(f"""
        SELECT w.game_date, w.offense_snap_pct, w.target_share,
               w.targets, w.carries, w.pass_attempts, w.pass_yds, w.rush_yds, w.rec_yds, w.receptions,
               {col} AS v
        FROM nfl_player_games w
        WHERE w.player_id=:p AND w.game_date < :d
        ORDER BY w.game_date DESC LIMIT 17"""),
        {"p": player_id, "d": ctx["start_time"].date()})).all()[::-1]
    if len(hist) < MIN_GAMES:
        raise ValueError(f"only {len(hist)} games of history")

    vals = np.array([h.v for h in hist], float)
    mu, sd = B.ewm_mean_std(vals, halflife=3.0)     # NFL roles change fast and samples are short
    flags: list[str] = []

    pos = ctx["position"] or "WR"
    pos_equiv = list(NFL_POS_EQUIV.get(pos, (pos,)))
    opp = (await s.execute(text(f"""
        WITH per_game AS (
            SELECT w.opp_abbr, w.game_id, SUM({col}) AS v
            FROM nfl_player_games w
            LEFT JOIN players p ON p.id = w.player_id
            WHERE (w.season=:season OR w.game_date > CAST(:d AS date) - 400)
              AND w.game_date < :d
              AND COALESCE(NULLIF(w.position,''), p.position) = ANY(:pos)
            GROUP BY 1,2
        )
        SELECT AVG(v) FILTER (WHERE opp_abbr=:opp) opp_pg,
               COUNT(*) FILTER (WHERE opp_abbr=:opp) n,
               AVG(v) lg
        FROM per_game"""),
        {"season": int(ctx["season"]), "pos": pos_equiv, "opp": ctx["opp"],
         "d": ctx["start_time"].date()})).first()
    o_fac = B.opponent_factor(float(opp.opp_pg or 0), float(opp.lg or 0), int(opp.n or 0), k=5.0)
    try:
        from app.engine import matchup as MU
        if pos in ("WR", "TE"):
            cov_f, cov_flag = MU.wr_coverage_factor(float(opp.opp_pg or 0), float(opp.lg or 0), int(opp.n or 0))
            if cov_flag:
                o_fac = 0.55 * o_fac + 0.45 * cov_f
                flags.append(cov_flag)
    except Exception as e:
        log.debug("NFL coverage matchup skipped: %s", e)

    wx = await latest_weather(s, ctx["id"])
    w_fac, wflags = B.weather_factor(market_key, wx and wx["wind_mph"], wx and wx["precip_prob"],
                                     wx and wx["temp_f"], "dome" if ctx["indoor"] else "open")
    flags += wflags

    rest = await team_rest(s, ctx["id"], ctx["team_abbr"]) or {}
    if rest.get("short_week"):
        flags.append("SHORT WEEK (TNF)")
    if rest.get("off_bye"):
        flags.append("OFF BYE")

    role = [h.offense_snap_pct for h in hist if h.offense_snap_pct is not None]
    label = "snap%"
    if len(role) < 6:
        role, label = [h.target_share for h in hist if h.target_share is not None], "target share"
    if len(role) >= 6 and abs(np.mean(role[-3:]) - np.mean(role[:-3])) > 0.10:
        flags.append(f"ROLE CHANGE: {label} {np.mean(role[:-3]):.0%} -> {np.mean(role[-3:]):.0%} (last 3)")

    mean = mu * o_fac * w_fac
    vol_meta: dict = {}
    try:
        from app.engine import nfl_volume as NV
        from app.engine import matchup as MU

        gl = (await s.execute(text("""
            SELECT market_type, side, point FROM odds_snapshots
            WHERE game_id=:g AND market_type IN ('totals','spreads') AND captured_at <= :t
            ORDER BY captured_at DESC LIMIT 8"""),
            {"g": ctx["id"], "t": ctx["start_time"]})).mappings().all()
        total = next((float(r["point"]) for r in gl if r["market_type"] == "totals" and r["side"] == "over" and r["point"] is not None), None)
        home_spr = next((float(r["point"]) for r in gl if r["market_type"] == "spreads" and r["side"] == "home" and r["point"] is not None), None)
        side_spr = None if home_spr is None else (home_spr if ctx["team_abbr"] == ctx["home"] else -home_spr)
        team_vol = (await s.execute(text("""
            SELECT AVG(pass_attempts) FILTER (WHERE pass_attempts > 0) pass_att,
                   AVG(carries) FILTER (WHERE carries > 0) rush_att
            FROM (
              SELECT game_id, SUM(pass_attempts) pass_attempts, SUM(carries) carries
              FROM nfl_player_games
              WHERE team_abbr=:tm AND game_date < :d
                AND (season=:season OR game_date > CAST(:d AS date) - 400)
              GROUP BY game_id ORDER BY MAX(game_date) DESC LIMIT 6
            ) t"""),
            {"tm": ctx["team_abbr"], "d": ctx["start_time"].date(), "season": int(ctx["season"])})).first()
        script = NV.team_script(total, side_spr)
        factors = NV.volume_factors(
            script,
            float(team_vol.pass_att) if team_vol and team_vol.pass_att else None,
            float(team_vol.rush_att) if team_vol and team_vol.rush_att else None,
        )
        primary = expr.split("+")[0]
        vfac = factors.get(primary, 1.0) if factors else 1.0
        box_f, box_flag = MU.stacked_box_factor(side_spr, pos)
        if box_flag and primary in ("carries", "rush_yds", "rush_tds"):
            vfac *= box_f
            flags.append(box_flag)

        # Share × efficiency blend for volume yards / attempts
        bias = NV.pass_yards_bias(market_key)
        share = None
        player_eff = None
        team_att = None
        if script and primary in ("pass_yds", "pass_attempts", "completions") and pos == "QB":
            team_att = factors.get("_pass_att_team") or (float(team_vol.pass_att) if team_vol and team_vol.pass_att else None)
            att = np.array([float(h.pass_attempts or 0) for h in hist], float)
            share = 0.95  # starting QB takes essentially all attempts
            yds = np.array([float(h.pass_yds or 0) for h in hist], float)
            if att.sum() > 0:
                player_eff = NV.efficiency_from_volume(float(np.mean(att[-6:])), float(np.mean(yds[-6:])))
        elif script and primary in ("targets", "receptions", "rec_yds"):
            team_att = factors.get("_pass_att_team") or (float(team_vol.pass_att) if team_vol and team_vol.pass_att else None)
            shares = [float(h.target_share) for h in hist if h.target_share is not None]
            if shares:
                share = float(np.mean(shares[-6:]))
            else:
                tg = np.array([float(h.targets or 0) for h in hist], float)
                if team_att and tg.sum() > 0:
                    share = NV.usage_share(float(np.mean(tg[-6:])), float(team_vol.pass_att or team_att))
            if primary == "rec_yds":
                tg = np.array([float(h.targets or 0) for h in hist], float)
                ry = np.array([float(h.rec_yds or 0) for h in hist], float)
                player_eff = NV.efficiency_from_volume(float(np.mean(tg[-6:]) or 1), float(np.mean(ry[-6:])))
            elif primary == "receptions":
                tg = np.array([float(h.targets or 0) for h in hist], float)
                rc = np.array([float(h.receptions or 0) for h in hist], float)
                player_eff = NV.efficiency_from_volume(float(np.mean(tg[-6:]) or 1), float(np.mean(rc[-6:])))
            else:
                player_eff = 1.0
        elif script and primary in ("carries", "rush_yds"):
            team_att = factors.get("_rush_att_team") or (float(team_vol.rush_att) if team_vol and team_vol.rush_att else None)
            car = np.array([float(h.carries or 0) for h in hist], float)
            if team_att and car.sum() > 0:
                share = NV.usage_share(float(np.mean(car[-6:])), float(team_vol.rush_att or team_att))
            if primary == "rush_yds":
                ry = np.array([float(h.rush_yds or 0) for h in hist], float)
                player_eff = NV.efficiency_from_volume(float(np.mean(car[-6:]) or 1), float(np.mean(ry[-6:])))
            else:
                player_eff = 1.0

        if share is not None and team_att:
            before = mean
            # Work in pre-opp space then re-apply opp/weather so share path stays consistent
            base = mu
            new_mu, smeta = NV.share_efficiency_mean(
                team_attempts=float(team_att) * (vfac if primary in ("pass_attempts", "targets", "carries") else 1.0),
                player_share=share, player_eff=player_eff, ewm_mean=base,
                blend=0.40, bias=bias,
            )
            mean = new_mu * o_fac * w_fac * (vfac if primary in ("pass_yds", "rec_yds", "rush_yds", "receptions", "completions") else 1.0)
            flags.append(f"USAGE×EFF {smeta.get('volume_path')} share={share:.0%} {before:.1f}->{mean:.1f}")
            vol_meta = dict(volume_factor=round(vfac, 4), dk_total=total, spread_for_side=side_spr,
                            team_points=script.team_points if script else None,
                            pass_rate=script.pass_rate if script else None, **smeta)
        elif script and abs(vfac - 1.0) >= 0.02:
            before = mean
            mean = mean * vfac * bias
            flags.append(f"TEAM VOLUME x{vfac:.3f} (DK total {total}, script pass {script.pass_rate:.0%}) {before:.1f}->{mean:.1f}")
            vol_meta = dict(volume_factor=round(vfac, 4), dk_total=total, spread_for_side=side_spr,
                            team_points=script.team_points, pass_rate=script.pass_rate, bias=bias)
        elif bias != 1.0:
            mean *= bias
            vol_meta = dict(bias=bias)
            flags.append(f"PASS YDS BIAS x{bias:.2f}")
    except Exception as e:
        log.debug("NFL volume script skipped: %s", e)

    from app.engine import nfl_volume as NV
    yb = NV.yardage_bias(market_key or expr)
    if yb != 1.0:
        mean *= yb
        flags.append(f"YARDAGE BIAS x{yb:.2f}")

    cv = await league_cv(s, "NFL", col, pos)
    sd = max(shrink_sd(sd * mean / mu if mu else sd, len(vals), mean, cv), 0.5 * mean**0.5, 0.25)
    w = B.ewm_weights(len(vals), 3.0)
    return Projection(
        player_id, ctx["id"], "", fit(family, mean, sd), mean, sd, len(vals), vals, w,
        dict(ewm_mean=mu, opp_factor=o_fac, opp_allowed_pg=_f(opp.opp_pg), league_allowed_pg=_f(opp.lg),
             position=pos, weather_factor=w_fac,
             weather=wx and {k: wx[k] for k in ("temp_f", "wind_mph", "precip_prob", "source")},
             rest=rest and {k: rest[k] for k in ("days_rest", "off_bye", "short_week")},
             **vol_meta),
        flags,
    )


# ---------------------------------------------------------------------------
async def project(s: AsyncSession, game_id: int, player_id: int, market_key: str) -> Projection:
    _key, sport, _label, expr, family = MARKET_INDEX[market_key]
    ctx = await _game_ctx(s, game_id, player_id)
    proj = await (_nba(s, ctx, player_id, expr, family) if sport == "NBA"
                  else _nfl(s, ctx, player_id, expr, family, market_key))
    proj.market_key = market_key
    proj.inputs["player_name"] = ctx.get("full_name")
    from app.engine.redistribution import play_probability

    inj = await latest_injury(s, player_id, ctx["start_time"])
    if inj and inj["status"] not in ("Active",):
        proj.flags.insert(0, f"PLAYER STATUS: {inj['status']} ({inj.get('injury') or 'n/a'}) - "
                              "DK voids props if he doesn't play, but minutes may be limited")
        proj.inputs["injury"] = {k: (str(v) if v is not None else None) for k, v in inj.items()}
        proj.inputs["p_active"] = play_probability(inj["status"])
    else:
        proj.inputs["p_active"] = 1.0
    return proj

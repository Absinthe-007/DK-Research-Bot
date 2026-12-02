"""
NFL team volume from the DraftKings total + spread, allocated by recent usage share.

Absinthe-Predictions style: team plays/yards environment × player target or carry share ×
efficiency. Pure functions so projector / statboard / tests share one path.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeamScript:
    team_points: float
    opp_points: float
    pass_rate: float          # share of offensive plays that are passes
    plays: float              # estimated offensive plays


def implied_team_points(total: float, spread_for_side: float) -> tuple[float, float]:
    """DK total + side spread -> (team points, opponent points). Spread is from this team's view
    (negative = favourite)."""
    team = float(total) / 2.0 - float(spread_for_side) / 2.0
    opp = float(total) - team
    return max(3.0, team), max(3.0, opp)


def team_script(
    total: float | None,
    spread_for_side: float | None,
    *,
    baseline_plays: float = 64.0,
    baseline_pass_rate: float = 0.58,
) -> TeamScript | None:
    """Game-script environment for one side. None when the book has no total yet."""
    if total is None or total <= 0:
        return None
    spread = 0.0 if spread_for_side is None else float(spread_for_side)
    team_pts, opp_pts = implied_team_points(float(total), spread)
    # Trailing teams pass more; high totals also push pace slightly.
    deficit = opp_pts - team_pts
    pass_rate = baseline_pass_rate + 0.012 * deficit + 0.004 * (team_pts - 22.0)
    pass_rate = float(min(0.72, max(0.45, pass_rate)))
    plays = baseline_plays * (float(total) / 45.0) ** 0.35
    plays = float(min(75.0, max(55.0, plays)))
    return TeamScript(team_pts, opp_pts, pass_rate, plays)


def volume_factors(
    script: TeamScript | None,
    team_pass_att_avg: float | None,
    team_rush_att_avg: float | None,
    *,
    ypa: float = 7.0,
    ypc: float = 4.3,
) -> dict[str, float]:
    """Multipliers vs a player's recent per-game baseline for volume-tied stats.

    Scales attempts/yards toward the scripted team environment; TDs scale with implied points.
    """
    if script is None:
        return {}
    pass_att = script.plays * script.pass_rate
    rush_att = script.plays * (1.0 - script.pass_rate)
    base_pass = float(team_pass_att_avg) if team_pass_att_avg and team_pass_att_avg > 0 else pass_att
    base_rush = float(team_rush_att_avg) if team_rush_att_avg and team_rush_att_avg > 0 else rush_att
    pass_f = float(min(1.25, max(0.80, pass_att / base_pass)))
    rush_f = float(min(1.25, max(0.80, rush_att / base_rush)))
    # Points environment for TDs (league ~22 team points as neutral)
    td_f = float(min(1.30, max(0.75, script.team_points / 22.0)))
    pass_yds_env = pass_att * ypa
    rush_yds_env = rush_att * ypc
    return {
        "pass_attempts": pass_f,
        "completions": pass_f,
        "pass_yds": pass_f,
        "pass_tds": td_f * (0.5 + 0.5 * pass_f),
        "interceptions": pass_f,
        "carries": rush_f,
        "rush_yds": rush_f,
        "rush_tds": td_f * (0.5 + 0.5 * rush_f),
        "targets": pass_f,
        "receptions": pass_f,
        "rec_yds": pass_f,
        "rec_tds": td_f * (0.5 + 0.5 * pass_f),
        "_pass_att_team": pass_att,
        "_rush_att_team": rush_att,
        "_pass_yds_team": pass_yds_env,
        "_rush_yds_team": rush_yds_env,
    }


def allocate_share(team_volume: float, share: float, *, floor: float = 0.0, cap: float | None = None) -> float:
    """Player expected volume = team volume × usage share."""
    v = max(floor, float(team_volume) * max(0.0, float(share)))
    return float(min(cap, v)) if cap is not None else float(v)


def blend_usage_mean(ewm_mean: float, usage_mean: float | None, weight: float = 0.45) -> float:
    """Convex blend of the player's EWMA with a share-implied mean when usage is available."""
    if usage_mean is None or usage_mean <= 0 or ewm_mean <= 0:
        return float(max(0.0, ewm_mean))
    w = min(1.0, max(0.0, weight))
    return float(w * usage_mean + (1.0 - w) * ewm_mean)


def usage_share(recent_player: float, recent_team: float) -> float | None:
    if recent_team is None or recent_team <= 0 or recent_player is None:
        return None
    return float(min(0.55, max(0.0, recent_player / recent_team)))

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


# Graded board (Dec 2026): pass yards ran ~+5.7 high. Haircut efficiency, not attempts.
PASS_YARDS_BIAS = 0.93          # multiply pass_yds mean
PASS_YPA_CAP = 8.2              # refuse implied YPA above this when blending


def efficiency_from_volume(attempts: float, yards: float) -> float | None:
    if attempts is None or attempts <= 0 or yards is None:
        return None
    return float(yards / attempts)


def share_efficiency_mean(
    *,
    team_attempts: float | None,
    player_share: float | None,
    player_eff: float | None,
    ewm_mean: float,
    blend: float = 0.40,
    bias: float = 1.0,
) -> tuple[float, dict]:
    """team volume × usage share × efficiency, blended with the player's EWMA.

    Returns (mean, audit dict). Falls back to ewm_mean when share/volume missing.
    """
    meta: dict = {}
    if not team_attempts or team_attempts <= 0 or player_share is None or player_share <= 0:
        mean = float(max(0.0, ewm_mean * bias))
        return mean, dict(meta, volume_path="ewm_only", bias=bias)
    usage_vol = allocate_share(team_attempts, player_share)
    eff = player_eff if player_eff and player_eff > 0 else (
        ewm_mean / max(usage_vol, 1e-6) if ewm_mean > 0 else None
    )
    if eff is None or eff <= 0:
        mean = blend_usage_mean(ewm_mean, usage_vol, weight=blend) * bias
        return float(max(0.0, mean)), dict(meta, volume_path="share_only", share=player_share,
                                           team_att=team_attempts, bias=bias)
    eff = float(min(PASS_YPA_CAP, max(2.5, eff)))
    usage_mean = usage_vol * eff
    mean = blend_usage_mean(ewm_mean, usage_mean, weight=blend) * bias
    return float(max(0.0, mean)), dict(
        meta, volume_path="share_eff", share=round(player_share, 4),
        team_att=round(team_attempts, 2), eff=round(eff, 3),
        usage_mean=round(usage_mean, 2), bias=bias,
    )


def pass_yards_bias(market_or_stat: str) -> float:
    key = (market_or_stat or "").lower()
    if key in ("player_pass_yds", "pass_yds"):
        return PASS_YARDS_BIAS
    return 1.0


# Model-only projections (no DraftKings line). Graded Oct 27–Dec 21, sum(actual) / sum(projected):
#   rec_yds 0.93 (n=1100), receptions 0.95 (n=1514), rush_yds 1.03 (n=540, so no haircut).
YARDAGE_BIAS = {
    "rec_yds": 0.92,
    "player_reception_yds": 0.92,
    "receptions": 0.95,
    "player_receptions": 0.95,
}


def yardage_bias(market_or_stat: str) -> float:
    return float(YARDAGE_BIAS.get((market_or_stat or "").lower(), 1.0))


# Line-anchored projections. A prop line is a MEDIAN; turning it into a mean through a wide, skewed
# distribution overshoots, and YARDAGE_BIAS cannot reach it because the scan's slate calibration cancels it.
# Graded ratios: rec_yds 0.905 (n=549), rush_yds 0.859 (n=242), receptions 0.852 (n=135, rounded toward 1).
# Fit before Nov 30, checked on Nov 30–Dec 21: MAE rec_yds 23.24 -> 22.64, rush_yds 24.96 -> 23.40,
# receptions 1.88 -> 1.80. Applied to the displayed expected stat only; the scanner's over/under
# chances keep the uncorrected distribution, whose median (what a line is about) is already right.
ANCHORED_BIAS = {"rec_yds": 0.90, "rush_yds": 0.86, "receptions": 0.87}


def anchored_bias(stat: str) -> float:
    return float(ANCHORED_BIAS.get((stat or "").lower(), 1.0))

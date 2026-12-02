"""
Dynamic baselines + contextual adjustment factors.

Everything here is a pure function so it can be unit-tested and back-tested in isolation.
The CONTEXT coefficients (weather, rest) are reasonable public-research priors, not fitted
values - treat them as starting points and calibrate with scripts/backtest.py on your data.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Recency weighting
# ---------------------------------------------------------------------------
def ewm_weights(n: int, halflife: float = 4.0) -> np.ndarray:
    """Weights for a series ordered OLDEST -> NEWEST. Newest game weight 1, a game
    `halflife` games ago weight 0.5. halflife=4 puts ~50% of total weight on the last
    ~4 games for a 20-game sample - matching 'favor the last 3-5 games' while keeping
    season context."""
    if n <= 0:
        return np.array([], dtype=float)
    hl = max(float(halflife), 0.1)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    return 0.5 ** (ages / hl)


def ewm_mean_std(values, halflife: float = 4.0) -> tuple[float, float]:
    """Exponentially weighted mean and (bias-corrected) weighted std."""
    x = np.asarray(values, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    w = ewm_weights(len(x), halflife)
    v1 = float(np.sum(w))
    if v1 <= 0:
        return float("nan"), float("nan")
    mu = float(np.sum(w * x) / v1)
    if len(x) < 2:
        return mu, float("nan")
    v2 = float(np.sum(w**2))
    denom = v1 - (v2 / v1)
    if denom <= 1e-12:
        return mu, 0.0
    var = max(0.0, float(np.sum(w * (x - mu) ** 2) / denom))  # reliability-weights correction
    return mu, float(var**0.5)


def shrink(sample: float, n: float, prior: float, k: float) -> float:
    """Empirical-Bayes shrinkage: k = sample size at which sample and prior get equal weight."""
    if n <= 0:
        return float(prior)
    return float((n * sample + k * prior) / (n + k))


# ---------------------------------------------------------------------------
# Opponent / pace
# ---------------------------------------------------------------------------
def opponent_factor(
    opp_allowed_pg: float, league_allowed_pg: float, games: int, k: float = 8.0
) -> float:
    """Defense-vs-position multiplier, shrunk toward 1.0.
    e.g. opponent allows 28 PRA/g to guards vs league 25 -> raw 1.12; with 6 games
    and k=8 -> 1 + 0.12 * 6/14 = 1.051. Early-season defensive splits are mostly noise, hence k."""
    if not league_allowed_pg or league_allowed_pg <= 0 or not games or games <= 0:
        return 1.0
    raw = opp_allowed_pg / league_allowed_pg
    shrunk = shrink(raw, games, 1.0, k)
    return float(np.clip(shrunk, 0.80, 1.25))


def nba_pace_factor(team_pace: float, opp_pace: float, league_pace: float) -> float:
    """Expected game possessions ~ team_pace * opp_pace / league_pace (log5-style).
    Relative to the player's own team pace (which his baseline already reflects)
    that is opp_pace / league_pace."""
    if not (team_pace and opp_pace and league_pace) or league_pace <= 0:
        return 1.0
    return float(np.clip(opp_pace / league_pace, 0.90, 1.12))


# ---------------------------------------------------------------------------
# NFL weather
# ---------------------------------------------------------------------------
PASS_MARKETS = {
    "player_pass_yds", "player_pass_completions", "player_pass_tds",
    "player_reception_yds", "player_receptions", "player_pass_attempts",
}
RUSH_MARKETS = {"player_rush_yds", "player_rush_attempts"}


def weather_factor(
    market_key: str,
    wind_mph: float | None,
    precip_prob: float | None,
    temp_f: float | None,
    roof: str = "open",
) -> tuple[float, list[str]]:
    """Multiplicative adjustment + human-readable flags.

    Priors (public research on NFL pbp, 2000-2023):
      * passing efficiency is ~flat below ~10 mph sustained wind, then degrades
        ~1-1.5%/mph; >20 mph games see ~15-20% fewer pass yards.
      * heavy precipitation: ~4-6% fewer pass yds, slight shift to the run.
      * extreme cold (<20F): small (~3%) passing decline, mostly via ball handling.
    """
    if roof == "dome":
        return 1.0, []
    f, flags = 1.0, []
    if wind_mph is not None and wind_mph > 10:
        flags.append(f"WIND {wind_mph:.0f} mph")
        if market_key in PASS_MARKETS:
            f *= max(0.80, 1 - 0.0125 * (wind_mph - 10))
        elif market_key in RUSH_MARKETS:
            f *= min(1.06, 1 + 0.004 * (wind_mph - 10))
    if precip_prob is not None and precip_prob >= 0.6:
        flags.append(f"PRECIP {precip_prob:.0%}")
        if market_key in PASS_MARKETS:
            f *= 0.95
        elif market_key in RUSH_MARKETS:
            f *= 1.02
    if temp_f is not None and temp_f < 20:
        flags.append(f"COLD {temp_f:.0f}F")
        if market_key in PASS_MARKETS:
            f *= 0.97
    if roof == "retractable" and flags:
        # NFL retractable roofs almost always close in rain/cold/high wind
        flags.append("RETRACTABLE ROOF - likely closed, weather adj dampened")
        f = 1.0 + 0.25 * (f - 1.0)
    return f, flags


# ---------------------------------------------------------------------------
# NBA rest / minutes
# ---------------------------------------------------------------------------
def nba_minutes_factor(
    is_b2b: bool, is_3in4: bool, age: int | None = None
) -> tuple[float, list[str]]:
    """Minutes multiplier. B2B second legs average ~2-4% fewer minutes for rotation
    players (and higher DNP-rest risk for stars, which is FLAGGED rather than baked
    into the mean)."""
    f, flags = 1.0, []
    if is_b2b:
        f *= 0.965 if is_3in4 else 0.97
        lbl = "BACK-TO-BACK (2nd leg, 3-in-4)" if is_3in4 else "BACK-TO-BACK (2nd leg)"
        flags.append(f"{lbl} - check load-management news")
    return f, flags


def rotation_minutes(
    minutes: np.ndarray,
    starters: np.ndarray | None = None,
    *,
    cameo_floor: float = 8.0,
    min_rot: int = 3,
    start_rate_thr: float = 0.6,
    lookback: int = 8,
    k: float = 4.0,
    live_starter: bool | None = None,
    typical_starter_mpg: float = 32.0,
    typical_bench_cap: float = 28.0,
) -> tuple[float, float, list[str]]:
    """Starter/bench-aware minutes prior for tonight.

    1. Drop sub-`cameo_floor` injury-exit cameos when enough longer games exist.
    2. If the player usually starts, shrink toward starter-only MPG.
    3. Pre-game confirmed lineup (`live_starter`) nudges the prior: True -> lean starter,
       False -> soft-cap toward a bench role.
    """
    flags: list[str] = []
    x = np.asarray(minutes, float)
    if len(x) == 0:
        return float("nan"), float("nan"), flags
    rot = x[x >= cameo_floor] if (x >= cameo_floor).sum() >= min_rot else x
    min_mu, sd_raw = ewm_mean_std(rot)
    st = None if starters is None else np.asarray(starters, bool)
    if st is not None and len(st) == len(x):
        rot_mask = x >= cameo_floor if (x >= cameo_floor).sum() >= min_rot else np.ones(len(x), bool)
        st_rot = st[rot_mask]
        mins_rot = x[rot_mask]
        start_rate = float(st_rot[-lookback:].mean()) if len(st_rot) else 0.0
        starter_mins = mins_rot[st_rot]
        if len(starter_mins) >= min_rot and start_rate >= start_rate_thr:
            st_mu, _ = ewm_mean_std(starter_mins)
            min_mu = shrink(st_mu, len(starter_mins), min_mu, k)
            flags.append(f"STARTER PRIOR ({start_rate:.0%} recent starts) -> {min_mu:.1f} mpg")
    if live_starter is True:
        before = min_mu
        min_mu = shrink(max(min_mu, typical_starter_mpg), 3.0, min_mu, 2.0)
        flags.append(f"CONFIRMED STARTER tonight ({before:.1f} -> {min_mu:.1f})")
    elif live_starter is False and min_mu == min_mu:
        before = min_mu
        min_mu = min(min_mu, shrink(min(min_mu, typical_bench_cap), 2.0, min_mu, 3.0))
        if abs(min_mu - before) >= 0.5:
            flags.append(f"CONFIRMED BENCH tonight ({before:.1f} -> {min_mu:.1f})")
    return float(min_mu), float(sd_raw) if sd_raw == sd_raw else 0.0, flags


def blowout_minutes_factor(
    proj_min: float, spread_for_side: float | None, *, blow_k: float = 0.008, blow_thr: float = 7.0,
) -> float:
    """Haircut rotation minutes when the DK spread implies garbage time. Favourites lose more."""
    if not blow_k or spread_for_side is None or proj_min <= 0:
        return 1.0
    over = max(0.0, abs(spread_for_side) - blow_thr)
    weight = 1.0 if spread_for_side < 0 else 0.6
    return float(max(0.88, 1.0 - blow_k * over * weight * min(1.0, proj_min / 34.0)))


def with_without_factor(rate_with: float, n_with: int, rate_without: float, n_without: int,
                        k: float = 6.0) -> float:
    """Usage-redistribution multiplier when a teammate is OUT, from the player's own per-minute
    production in games that teammate missed. Shrunk toward 1.0 because n_without is usually
    tiny (and those games are confounded by other absences)."""
    if not n_without or not rate_with:
        return 1.0
    return shrink(rate_without / rate_with, n_without, 1.0, k)


def injury_return_ramp(
    minutes: np.ndarray,
    *,
    gap_days: float | None,
    typical_mpg: float | None = None,
    long_gap_days: float = 14.0,
) -> tuple[float, list[str]]:
    """Haircut minutes when a player is returning from a long absence.

    Uses the latest healthy MPG as the ceiling and applies a ramp: first game back after
    2+ weeks ≈ 75% of typical, second week ≈ 88%. Short gaps are a no-op.
    """
    flags: list[str] = []
    x = np.asarray(minutes, float)
    if len(x) == 0 or gap_days is None or gap_days < long_gap_days:
        return 1.0, flags
    base = float(typical_mpg) if typical_mpg and typical_mpg > 0 else float(np.mean(x[-5:]))
    if base <= 0:
        return 1.0, flags
    # Longer the gap, deeper the first-game haircut (floor 70%).
    extra = min(1.0, (float(gap_days) - long_gap_days) / 28.0)
    ramp = 0.75 - 0.05 * extra
    ramp = float(max(0.70, min(0.90, ramp)))
    flags.append(f"RETURN RAMP x{ramp:.2f} after {gap_days:.0f}d gap (typ {base:.1f} mpg)")
    return ramp, flags


def role_shock_minutes(
    recent_mpg: float,
    season_mpg: float | None,
    *,
    drop_thr: float = 0.22,
) -> tuple[float, list[str]]:
    """When recent minutes crashed vs season role (starter demoted / committee), trust recent."""
    flags: list[str] = []
    if not season_mpg or season_mpg <= 0 or recent_mpg <= 0:
        return 1.0, flags
    if recent_mpg < season_mpg * (1.0 - drop_thr):
        # Soft-blend toward the lower recent role rather than a hard replace.
        target = 0.55 * recent_mpg + 0.45 * (season_mpg * 0.85)
        fac = target / max(recent_mpg, 1e-6)
        # Caller multiplies projected minutes by this after setting them from recent;
        # when recent is already low, fac≈1. Keep a mild further haircut vs stale season hope.
        fac = float(min(1.0, max(0.85, season_mpg and recent_mpg / season_mpg or 1.0)))
        if fac < 0.98:
            flags.append(f"ROLE SHOCK minutes (recent {recent_mpg:.1f} vs season {season_mpg:.1f})")
        return fac, flags
    if recent_mpg > season_mpg * (1.0 + drop_thr) and season_mpg >= 18:
        # Breakout / injury promotion: don't fully trust one hot week — shrink 10% toward season.
        fac = float(shrink(1.0, 3.0, season_mpg / recent_mpg, 4.0))
        fac = float(min(1.0, max(0.90, fac)))
        if fac < 0.99:
            flags.append(f"ROLE SURGE capped (recent {recent_mpg:.1f} vs season {season_mpg:.1f})")
        return fac, flags
    return 1.0, flags

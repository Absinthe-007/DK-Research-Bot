"""
Auto-fit per-market model weights from graded projections.

For each market, find w in [0, 1] minimizing MAE of w·model + (1−w)·market vs actual,
using the last 30 days of projection rows that stored both means. Falls back to the
static MODEL_WEIGHT_BY_MARKET table when a market has too few samples.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
from sqlalchemy import text

from app.config import MODEL_WEIGHT_BY_MARKET, get_settings

log = logging.getLogger(__name__)

FIT_SQL = """
SELECT p.market_key,
       (p.inputs->>'model_mean')::float AS model_mean,
       (p.inputs->>'market_mean')::float AS market_mean,
       sp.actual
FROM projections p
JOIN games g ON g.id = p.game_id
JOIN LATERAL (
    SELECT actual FROM stat_projections sp
    WHERE sp.game_id = p.game_id AND sp.player_id = p.player_id
      AND sp.actual IS NOT NULL
      AND (
        (p.market_key = 'player_points' AND sp.stat = 'pts') OR
        (p.market_key = 'player_rebounds' AND sp.stat = 'reb') OR
        (p.market_key = 'player_assists' AND sp.stat = 'ast') OR
        (p.market_key = 'player_threes' AND sp.stat = 'fg3m') OR
        (p.market_key = 'player_steals' AND sp.stat = 'stl') OR
        (p.market_key = 'player_blocks' AND sp.stat = 'blk') OR
        (p.market_key = 'player_turnovers' AND sp.stat = 'tov') OR
        (p.market_key = 'player_points_rebounds_assists' AND sp.stat = 'pra') OR
        (p.market_key = 'player_pass_yds' AND sp.stat = 'pass_yds') OR
        (p.market_key = 'player_rush_yds' AND sp.stat = 'rush_yds') OR
        (p.market_key = 'player_reception_yds' AND sp.stat = 'rec_yds') OR
        (p.market_key = 'player_receptions' AND sp.stat = 'receptions') OR
        (p.market_key = 'player_pass_attempts' AND sp.stat = 'pass_attempts') OR
        (p.market_key = 'player_pass_completions' AND sp.stat = 'completions') OR
        (p.market_key = 'player_rush_attempts' AND sp.stat = 'carries')
      )
    LIMIT 1
) sp ON true
WHERE g.start_time > now() - interval '30 days'
  AND p.inputs ? 'model_mean' AND p.inputs ? 'market_mean'
  AND (p.inputs->>'model_mean')::float > 0
  AND (p.inputs->>'market_mean')::float > 0
"""

MIN_N = 40
GRID = np.linspace(0.05, 0.85, 17)


def fit_weight(model: np.ndarray, market: np.ndarray, actual: np.ndarray) -> float:
    """Grid-search w minimizing MAE; ties keep the smaller w (lean market)."""
    best_w, best_mae = 0.25, float("inf")
    for w in GRID:
        pred = w * model + (1.0 - w) * market
        mae = float(np.mean(np.abs(pred - actual)))
        if mae < best_mae - 1e-9 or (abs(mae - best_mae) < 1e-9 and w < best_w):
            best_w, best_mae = float(w), mae
    return best_w


async def fitted_weights(session) -> dict[str, float]:
    """market_key -> w. Starts from static defaults, overlays fitted values where n >= MIN_N."""
    st = get_settings()
    out = dict(MODEL_WEIGHT_BY_MARKET)
    out_default = float(st.model_weight)
    try:
        rows = (await session.execute(text(FIT_SQL))).mappings().all()
    except Exception as e:
        log.warning("weight fit skipped: %s", e)
        return out

    by_m: dict[str, list] = defaultdict(list)
    for r in rows:
        by_m[r["market_key"]].append(r)

    for mk, items in by_m.items():
        if len(items) < MIN_N:
            continue
        model = np.array([float(x["model_mean"]) for x in items], float)
        market = np.array([float(x["market_mean"]) for x in items], float)
        actual = np.array([float(x["actual"]) for x in items], float)
        w = fit_weight(model, market, actual)
        # Shrink toward the static prior so one noisy month can't jump to 0 or 1.
        prior = float(MODEL_WEIGHT_BY_MARKET.get(mk, out_default))
        n = len(items)
        blended = (n * w + MIN_N * prior) / (n + MIN_N)
        out[mk] = float(min(0.85, max(0.05, blended)))
        log.info("fitted model weight %s: %.2f (n=%d, raw=%.2f, prior=%.2f)", mk, out[mk], n, w, prior)
    return out


def weight_for(market_key: str, fitted: dict[str, float] | None, default: float = 0.35) -> float:
    if fitted and market_key in fitted:
        return float(fitted[market_key])
    return float(MODEL_WEIGHT_BY_MARKET.get(market_key, default))

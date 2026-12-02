"""Fit honesty-shrink and probability calibrator from the graded picks ledger."""
from __future__ import annotations

import logging

from sqlalchemy import text

from app.config import get_settings
from app.engine.calibration import DEFAULT_SHRINK, ProbCalibrator, fit_shrink

log = logging.getLogger(__name__)

FIT_SQL = """
SELECT pk.model_prob, pk.edge, pk.result
FROM picks pk JOIN games g ON g.id=pk.game_id
WHERE pk.result IN ('win','loss') AND pk.edge IS NOT NULL
  AND g.start_time > now() - interval '30 days'
"""


async def _graded_rows(session) -> list[dict]:
    return [dict(r) for r in (await session.execute(text(FIT_SQL))).mappings().all()]


async def current_shrink(session) -> float:
    try:
        rows = await _graded_rows(session)
        return fit_shrink(
            [float(r["model_prob"]) for r in rows],
            [float(r["model_prob"]) - float(r["edge"]) for r in rows],
            [1 if r["result"] == "win" else 0 for r in rows],
        )
    except Exception as e:                     # never block a scan
        log.warning("shrink fit skipped, using default: %s", e)
        return DEFAULT_SHRINK


async def current_calibrator(session) -> ProbCalibrator:
    """Isotonic/Platt map from stated model_prob -> observed hit rate. Identity until enough graded picks."""
    st = get_settings()
    cal = ProbCalibrator(st.calibrator_method, st.calibrator_min_n)
    if not st.use_prob_calibrator:
        return cal
    try:
        rows = await _graded_rows(session)
        if not rows:
            return cal
        cal.fit(
            [float(r["model_prob"]) for r in rows],
            [1 if r["result"] == "win" else 0 for r in rows],
        )
        if cal.fitted:
            log.info("prob calibrator fitted (%s) on %d graded picks", cal.method, cal.n_fit)
        else:
            log.info("prob calibrator identity (n=%d < min_n=%d)", cal.n_fit, cal.min_n)
    except Exception as e:
        log.warning("calibrator fit skipped, using identity: %s", e)
    return cal

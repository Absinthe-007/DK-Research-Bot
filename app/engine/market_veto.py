"""
Prediction-market second opinion (Kalshi / Polymarket) as a soft veto.

When a PM fair probability disagrees hard with the model's side, suppress auto-flagging.
Missing PM quotes are a no-op (most player props aren't listed).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import text

log = logging.getLogger(__name__)

# How far the PM fair must sit against our side before we veto.
VETO_GAP = 0.08

PM_SQL = """
SELECT source, selection, line, cur_fair, cur_prob, home_team, away_team
FROM market_lines
WHERE sport = :sp
  AND source IN ('kalshi', 'polymarket')
  AND market_key = :mk
  AND commence_time > now() - interval '1 day'
  AND commence_time < now() + interval '8 days'
  AND cur_fair IS NOT NULL
"""


@dataclass(frozen=True)
class Veto:
    blocked: bool
    reason: str | None = None
    pm_fair: float | None = None
    source: str | None = None


def decide(side: str, model_prob: float, pm_fair: float | None, *, gap: float = VETO_GAP,
           source: str | None = None) -> Veto:
    """`pm_fair` is P(over) when available; for Under we compare against 1 - pm_fair."""
    if pm_fair is None:
        return Veto(False)
    fair_for_side = float(pm_fair) if side.lower() == "over" else 1.0 - float(pm_fair)
    if model_prob - fair_for_side >= gap and fair_for_side < 0.48:
        return Veto(
            True,
            f"PM VETO ({source or 'pm'} fair {fair_for_side:.0%} vs model {model_prob:.0%})",
            fair_for_side, source,
        )
    return Veto(False, None, fair_for_side, source)


async def load_pm_overs(session, sport: str, market_key: str) -> dict[tuple[str, float], tuple[float, str]]:
    """(selection_lower, line) -> (P_over_fair, source). Best-effort; empty on failure."""
    out: dict[tuple[str, float], tuple[float, str]] = {}
    try:
        rows = (await session.execute(text(PM_SQL), {"sp": sport, "mk": market_key})).mappings().all()
    except Exception as e:
        log.debug("PM load skipped: %s", e)
        return out
    for r in rows:
        sel = (r["selection"] or "").lower()
        # Prefer explicit Over rows; "yes" style markets treated as over.
        if not any(k in sel for k in ("over", "yes", "higher")):
            continue
        fair = r["cur_fair"] if r["cur_fair"] is not None else r["cur_prob"]
        if fair is None:
            continue
        key = (sel.split("|")[-1].strip(), float(r["line"] or 0))
        # Prefer kalshi if both present
        prev = out.get(key)
        if prev and prev[1] == "kalshi" and r["source"] != "kalshi":
            continue
        out[key] = (float(fair), r["source"])
    return out


def match_player_fair(pm: dict[tuple[str, float], tuple[float, str]],
                      player_name: str | None, line: float) -> tuple[float, str] | None:
    if not pm or not player_name:
        return None
    needle = player_name.lower()
    # Exact line first, then nearest within 0.5
    candidates = [(abs(ln - line), fair, src) for (sel, ln), (fair, src) in pm.items()
                  if needle in sel or sel in needle]
    if not candidates:
        return None
    candidates.sort()
    if candidates[0][0] > 0.6:
        return None
    return candidates[0][1], candidates[0][2]

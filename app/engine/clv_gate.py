"""
CLV / residual-gated flagging.

Only auto-flag a market when the graded ledger shows it has been +EV (or at least
non-losing on units) over a recent window. Markets with too few samples fall back
to the static preferred / no-flag tables in config.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import text

from app.config import NO_FLAG_MARKETS_DEFAULT, PREFERRED_MARKETS_DEFAULT

log = logging.getLogger(__name__)

GATE_SQL = """
SELECT p.market_key,
       COUNT(*) FILTER (WHERE p.result IN ('win','loss')) AS n,
       COALESCE(SUM(p.profit_units) FILTER (WHERE p.result IN ('win','loss','push')), 0) AS units,
       AVG(CASE WHEN p.result = 'win' THEN 1.0 WHEN p.result = 'loss' THEN 0.0 END) AS hit
FROM picks p
WHERE p.result IS NOT NULL
  AND p.first_flagged_at > now() - interval '60 days'
GROUP BY p.market_key
"""

MIN_N = 25


@dataclass(frozen=True)
class MarketGate:
    allow: bool
    soft_preferred: bool
    reason: str


def decide(market_key: str, n: int, units: float, hit: float | None,
           *, static_no_flag: set[str], static_preferred: set[str]) -> MarketGate:
    """Pure decision for one market from graded aggregates."""
    if market_key in static_no_flag and n < MIN_N:
        return MarketGate(False, False, "static no-flag (underfit)")
    if n < MIN_N:
        preferred = market_key in static_preferred
        return MarketGate(True, preferred, "underfit -> static table")
    if units < -2.0 or (hit is not None and hit < 0.48 and units <= 0):
        return MarketGate(False, False, f"graded cold (n={n}, units={units:+.1f})")
    preferred = units > 3.0 or market_key in static_preferred
    return MarketGate(True, preferred, f"graded ok (n={n}, units={units:+.1f})")


async def market_gates(session) -> dict[str, MarketGate]:
    """market_key -> gate. Always includes static no-flag / preferred as baseline."""
    static_no = set(NO_FLAG_MARKETS_DEFAULT)
    static_pref = set(PREFERRED_MARKETS_DEFAULT)
    out: dict[str, MarketGate] = {
        mk: MarketGate(False, False, "static no-flag") for mk in static_no
    }
    for mk in static_pref:
        out.setdefault(mk, MarketGate(True, True, "static preferred"))
    try:
        rows = (await session.execute(text(GATE_SQL))).mappings().all()
    except Exception as e:
        log.warning("CLV gate skipped: %s", e)
        return out
    for r in rows:
        mk = r["market_key"]
        gate = decide(
            mk, int(r["n"] or 0), float(r["units"] or 0),
            float(r["hit"]) if r["hit"] is not None else None,
            static_no_flag=static_no, static_preferred=static_pref,
        )
        out[mk] = gate
        log.info("CLV gate %s: allow=%s preferred=%s (%s)", mk, gate.allow, gate.soft_preferred, gate.reason)
    return out


def may_flag(market_key: str, gates: dict[str, MarketGate] | None, static_no_flag: set[str] | None = None) -> bool:
    if gates and market_key in gates:
        return gates[market_key].allow
    return market_key not in (static_no_flag or set(NO_FLAG_MARKETS_DEFAULT))

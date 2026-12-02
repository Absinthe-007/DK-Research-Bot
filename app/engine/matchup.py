"""
Deeper matchup factors beyond raw team-vs-position allowed.

NBA: shrink defense-vs-position already lives in opponent_factor; here we add a
guard/wing/big grouping tweak when the opponent's positional split is extreme.

NFL: pass-defense vs WR/TE (targets allowed), run-stuff vs RB (yards before contact
proxy = rush yards allowed / carry), and a stacked-box proxy from the game script
(big favourites face lighter boxes; big dogs face stacked boxes).
"""
from __future__ import annotations

from app.engine import baselines as B


NBA_POS_GROUP = {
    "G": "G", "PG": "G", "SG": "G", "CG": "G",
    "F": "F", "SF": "F", "PF": "F", "GF": "F", "FC": "F",
    "C": "C",
}


def nba_pos_group(position: str | None) -> str:
    p = (position or "").upper().replace("-", "")
    if p in NBA_POS_GROUP:
        return NBA_POS_GROUP[p]
    # ESPN sometimes sends "G-F"
    for ch in ("G", "F", "C"):
        if ch in p:
            return ch
    return "F"


def stacked_box_factor(spread_for_side: float | None, position: str | None) -> tuple[float, str | None]:
    """RB rush environment from game script. Big dogs face stacked boxes (fewer rush yards);
    big favourites lean run. Mild effect so it doesn't fight the volume script."""
    if spread_for_side is None:
        return 1.0, None
    pos = (position or "").upper()
    if pos not in ("RB", "FB", "HB"):
        return 1.0, None
    # Positive spread = underdog → more stacked boxes against the run
    if spread_for_side >= 7.0:
        return 0.94, f"STACKED BOX vs {pos} (dog {spread_for_side:+.1f})"
    if spread_for_side <= -7.0:
        return 1.04, f"LIGHT BOX vs {pos} (fav {spread_for_side:+.1f})"
    return 1.0, None


def wr_coverage_factor(opp_pass_allowed: float, league_pass_allowed: float, n: int) -> tuple[float, str | None]:
    """Pass-defense matchup for WR/TE receiving volume. Reuses opponent_factor shrink."""
    f = B.opponent_factor(opp_pass_allowed, league_pass_allowed, n, k=6.0)
    if abs(f - 1.0) < 0.03:
        return 1.0, None
    label = "SOFT" if f > 1.0 else "TOUGH"
    return f, f"{label} PASS D matchup x{f:.3f}"


def nba_pos_defense_factor(opp_pg: float, league_pg: float, n: int) -> tuple[float, str | None]:
    f = B.opponent_factor(opp_pg, league_pg, n, k=8.0)
    if abs(f - 1.0) < 0.025:
        return 1.0, None
    label = "SOFT" if f > 1.0 else "TOUGH"
    return f, f"{label} POS D x{f:.3f}"

"""DNP / p_active mixture on projection probs and void-aware EV screening."""
import numpy as np
import pytest

from app.engine.distributions import fit
from app.engine.ev import screen
from app.engine.projector import Projection


def _proj(p_active: float = 1.0) -> Projection:
    dist = fit("negbin", 22.0, 6.0)
    return Projection(
        player_id=1, game_id=1, market_key="player_points", dist=dist,
        mean=22.0, std=6.0, sample_size=20,
        history=np.full(20, 22.0), weights=np.ones(20),
        inputs={"p_active": p_active}, flags=[],
    )


def test_probs_scale_by_p_active_and_report_void():
    full = _proj(1.0).probs(21.5, blend=False)
    half = _proj(0.5).probs(21.5, blend=False)
    assert full["void"] == pytest.approx(0.0)
    assert half["void"] == pytest.approx(0.5)
    assert half["over"] == pytest.approx(full["over"] * 0.5)
    assert half["under"] == pytest.approx(full["under"] * 0.5)
    assert sum(half[k] for k in ("over", "under", "push", "void")) == pytest.approx(1.0)


def test_screen_void_does_not_count_as_loss():
    # 50% void, 30% win, 20% loss → EV = 0.30*b - 0.20 (void is flat)
    with_void = screen("Over", 21.5, -110, 0.30, push_prob=0.0, void_prob=0.50)
    no_void_wrong = screen("Over", 21.5, -110, 0.30, push_prob=0.0, void_prob=0.0)
    # Same win mass but treating the void mass as a loss would understate EV
    assert with_void.ev_per_unit > no_void_wrong.ev_per_unit
    assert with_void.ev_per_unit == pytest.approx(0.30 * (100 / 110) - 0.20, abs=1e-6)

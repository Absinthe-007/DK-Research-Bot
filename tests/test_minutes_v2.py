"""Minutes model v2: starter/bench priors, confirmed lineup nudge, blowout haircut."""
import numpy as np
import pytest

from app.engine import baselines as B


def test_rotation_minutes_drops_cameos_and_uses_starter_prior():
    # 4 healthy starts ~34 min, then a 3-min injury exit that should not drag MPG down.
    mins = np.array([34, 33, 35, 32, 3], float)
    starters = np.array([True, True, True, True, True])
    mu, sd, flags = B.rotation_minutes(mins, starters)
    assert mu > 30
    assert any("STARTER PRIOR" in f for f in flags)


def test_confirmed_starter_and_bench_overrides():
    mins = np.array([22, 20, 24, 18, 21], float)
    starters = np.array([False, False, False, False, False])
    base, _, _ = B.rotation_minutes(mins, starters)
    up, _, flags_up = B.rotation_minutes(mins, starters, live_starter=True)
    down, _, flags_down = B.rotation_minutes(mins, starters, live_starter=False)
    assert up > base
    assert any("CONFIRMED STARTER" in f for f in flags_up)
    assert down <= base
    assert any("CONFIRMED BENCH" in f for f in flags_down) or down == base


def test_blowout_minutes_fav_loses_more_than_dog():
    fav = B.blowout_minutes_factor(34.0, -14.0, blow_k=0.008)
    dog = B.blowout_minutes_factor(34.0, 14.0, blow_k=0.008)
    none = B.blowout_minutes_factor(34.0, None, blow_k=0.008)
    assert fav < dog < 1.0
    assert none == 1.0
    assert fav >= 0.88


def test_nba_max_factor_caps_teammate_boost():
    from app.engine import adjust as adj

    base = {1: 36.0, 2: 30.0, 3: 28.0, 4: 22.0, 5: 14.0}
    out = adj.conditional_multipliers(base, {1: "Out"}, cap=40.0, hi=adj.NBA_MAX_FACTOR, elasticity=adj.NBA_ELASTICITY)
    assert max(s.factor for s in out.values()) <= adj.NBA_MAX_FACTOR + 1e-9
    assert out[1].factor == 0.0

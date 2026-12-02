"""Auto-fit per-market model weights from graded residuals."""
import numpy as np
import pytest

from app.config import MODEL_WEIGHT_BY_MARKET
from app.engine import weight_fit as wf


def test_fit_weight_prefers_market_when_model_noisy():
    rng = np.random.default_rng(0)
    market = rng.normal(22.0, 1.0, 200)
    actual = market + rng.normal(0, 0.5, 200)
    model = actual + rng.normal(0, 4.0, 200)   # much noisier than the market
    w = wf.fit_weight(model, market, actual)
    assert w <= 0.35


def test_fit_weight_leans_model_when_model_is_truth():
    rng = np.random.default_rng(1)
    model = rng.normal(10.0, 2.0, 200)
    actual = model + rng.normal(0, 0.3, 200)
    market = actual + rng.normal(0, 3.0, 200)
    w = wf.fit_weight(model, market, actual)
    assert w >= 0.45


def test_weight_for_falls_back_to_static_table():
    assert wf.weight_for("player_points", None) == MODEL_WEIGHT_BY_MARKET["player_points"]
    assert wf.weight_for("player_points", {"player_points": 0.33}) == pytest.approx(0.33)
    assert wf.weight_for("unknown_market", {}, default=0.35) == pytest.approx(0.35)

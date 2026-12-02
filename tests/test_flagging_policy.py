"""Flagging policy for the Dec 2026 accuracy slice: preferred markets, honesty gate, calibration."""
from app.engine.calibration import ProbCalibrator, apply_shrink
from app.engine.ev import screen


def test_honesty_gate_kills_inflated_edges():
    # Raw edge 9% at -110, but honesty shrink 0.15 leaves ~1.35% — below the 2% floor.
    res = screen("Over", 24.5, -110, 0.61, 0.0, 0.52, edge_threshold=0.08)
    assert res.flagged and res.edge >= 0.08
    honest = apply_shrink(res.model_prob, res.fair_prob, 0.15)
    assert honest - res.fair_prob < 0.02


def test_preferred_threshold_flags_smaller_calibrated_edge():
    # 6% edge clears preferred (5%) but not the default 8% bar.
    preferred = screen("Over", 24.5, -110, 0.58, 0.0, 0.52, edge_threshold=0.05)
    default = screen("Over", 24.5, -110, 0.58, 0.0, 0.52, edge_threshold=0.08)
    assert preferred.flagged and not default.flagged


def test_calibrator_cools_overconfident_probs_before_edge():
    cal = ProbCalibrator("isotonic", min_n=50)
    # Synthetic: stated 0.70 only hits ~55%
    probs = [0.70] * 60 + [0.55] * 60
    outcomes = [1] * 33 + [0] * 27 + [1] * 33 + [0] * 27
    cal.fit(probs, outcomes)
    assert cal.fitted
    cooled = cal.predict(0.70)
    assert cooled < 0.70
    raw = screen("Over", 10.5, -110, 0.70, 0.0, 0.52, edge_threshold=0.08)
    adj = screen("Over", 10.5, -110, cooled, 0.0, 0.52, edge_threshold=0.08)
    assert raw.flagged
    assert adj.edge < raw.edge

"""Accuracy-slice v2: CLV gate, matchup, market veto, return ramp, share×eff, correlated Kelly."""
import numpy as np
import pytest

from app.engine import baselines as B
from app.engine import clv_gate as cg
from app.engine import matchup as MU
from app.engine import market_veto as MV
from app.engine import nfl_volume as NV
from app.engine.kelly import BetCandidate, allocate, same_game_scales


def test_clv_gate_blocks_cold_markets():
    cold = cg.decide("player_assists", 40, -12.0, 0.42,
                     static_no_flag=set(), static_preferred=set())
    assert cold.allow is False
    hot = cg.decide("player_points", 40, 8.0, 0.55,
                    static_no_flag=set(), static_preferred={"player_points"})
    assert hot.allow and hot.soft_preferred
    underfit = cg.decide("player_blocks", 5, 0.0, None,
                         static_no_flag=set(), static_preferred=set())
    assert underfit.allow  # fall back to static allow


def test_stacked_box_and_wr_coverage():
    dog, flag = MU.stacked_box_factor(10.0, "RB")
    fav, _ = MU.stacked_box_factor(-10.0, "RB")
    assert dog < 1.0 < fav and flag
    assert MU.stacked_box_factor(3.0, "WR") == (1.0, None)
    soft, sflag = MU.wr_coverage_factor(280.0, 220.0, 10)
    assert soft > 1.0 and sflag


def test_market_veto_only_when_pm_fights_side():
    assert MV.decide("Over", 0.62, 0.55).blocked is False
    v = MV.decide("Over", 0.62, 0.40)
    assert v.blocked and "VETO" in (v.reason or "")
    assert MV.decide("Under", 0.62, 0.70).blocked  # under side → fair 0.30


def test_injury_return_ramp_and_role_shock():
    mins = np.array([34, 33, 32, 35, 31], float)
    ramp, flags = B.injury_return_ramp(mins, gap_days=21.0)
    assert 0.70 <= ramp <= 0.90 and flags
    assert B.injury_return_ramp(mins, gap_days=5.0)[0] == 1.0
    shock, sflags = B.role_shock_minutes(18.0, 32.0)
    assert shock < 1.0 and sflags


def test_share_efficiency_and_pass_bias():
    mean, meta = NV.share_efficiency_mean(
        team_attempts=35.0, player_share=0.95, player_eff=7.0, ewm_mean=240.0, bias=0.93,
    )
    assert meta["volume_path"] == "share_eff"
    assert mean < 240.0  # bias + blend pulls off raw ewm when usage implies less
    assert NV.pass_yards_bias("player_pass_yds") == pytest.approx(0.93)
    assert NV.pass_yards_bias("player_receptions") == 1.0
    assert NV.yardage_bias("rec_yds") == pytest.approx(0.92)
    assert NV.yardage_bias("player_rush_yds") == 1.0      # model-only rushing never ran high
    assert NV.yardage_bias("receptions") == pytest.approx(0.95)


def test_anchored_bias_only_moves_nfl_rows_with_a_line():
    from app.engine.statboard import _rows_for
    def run(sport, stat, mk, anchors):
        return _rows_for(sport, 1, 2, {stat: 40.0}, {stat: 20.0}, {stat: "gamma"}, {}, {}, 10, anchors, {stat: mk})[0]
    mk = "player_reception_yds"
    r = run("NFL", "rec_yds", mk, {(1, 2, mk): 50.0})
    assert r["mean"] == pytest.approx(45.0) and r["anchored"] and r["model_mean"] == 40.0
    assert r["lo"] < r["mean"] < r["hi"]
    assert run("NFL", "rec_yds", mk, {})["mean"] == 40.0                       # no line: untouched here
    assert run("NBA", "pts", "player_points", {(1, 2, "player_points"): 50.0})["mean"] == 50.0


def test_nba_bias_keeps_pra_equal_to_its_parts():
    from app.engine.statboard import NBA_STATS, _rows_for
    means = {"minutes": 30.0, "pts": 20.0, "reb": 10.0, "ast": 5.0, "pra": 35.0}
    mks, fam = {k: NBA_STATS[k][2] for k in means}, {k: NBA_STATS[k][1] for k in means}
    def run(anchors):
        return {r["stat"]: r for r in _rows_for("NBA", 1, 2, means, {k: 4.0 for k in means}, fam, {}, {}, 10, anchors, mks)}
    r = run({})
    assert (r["minutes"]["mean"], r["pts"]["mean"], r["reb"]["mean"], r["ast"]["mean"]) == (30.0, 19.0, 9.7, 5.0)
    assert r["pra"]["mean"] == pytest.approx(33.7) and not r["pra"]["anchored"]
    r = run({(1, 2, "player_rebounds"): 8.0, (1, 2, "player_points"): 22.0})
    assert r["pts"]["mean"] == 22.0 and r["reb"]["mean"] == pytest.approx(7.76)
    assert r["pra"]["mean"] == pytest.approx(34.76) and r["pra"]["anchored"]


def test_side_record_counts_two_way_picks_only():
    from app.engine.record import side_record
    p = lambda side, result, kind="ou": dict(sport="NFL", kind=kind, side=side, price=-110, model_prob=.55,
                                             result=result, profit_units=.91 if result == "win" else -1.0)
    out = side_record([p("Over", "win"), p("Over", "loss"), p("Under", "win"), p("Under", "push"), p("Over", "win", "alt")])
    assert [(r["side"], r["n"], r["wins"], r["losses"]) for r in out["NFL"]] == [("Over", 2, 1, 1), ("Under", 1, 1, 0)]


def test_same_game_kelly_haircut():
    cands = [
        BetCandidate("a", 1, 0.60, -110),
        BetCandidate("b", 1, 0.58, -110),
        BetCandidate("c", 2, 0.59, -110),
    ]
    scales = same_game_scales(cands)
    assert scales["a"] == 1.0
    assert scales["b"] == pytest.approx(0.70)
    assert scales["c"] == 1.0
    out = allocate(cands, bankroll=1000, kelly_fraction=0.25, max_stake_pct=0.05, max_total_exposure_pct=0.5)
    assert out["a"]["stake_pct"] > out["b"]["stake_pct"]


def test_last_meetings_played_games_then_older_seasons():
    from app.export import last_meetings
    g = [dict(d=f"2026-12-{20 - i}", opp=o, tm="X", h=True, pf=100, pa=90, minutes=m, pts=10, reb=1, ast=1,
              fg3m=0, stl=0, blk=0, tov=0) for i, (o, m) in enumerate([("BOS", 0), ("BOS", 30), ("LAL", 25), ("BOS", 20), ("BOS", 31)])]
    old = {"LAL": [{"d": "2025-01-05", "o": "LAL"}, {"d": "2024-11-01", "o": "LAL"}], "BOS": [{"d": "2025-01-01", "o": "BOS"}]}
    out = last_meetings(g, ["BOS", "LAL", "MIA", "BOS"], old, "NBA")
    assert list(out) == ["BOS", "LAL"]
    assert [r["s"]["minutes"] for r in out["BOS"]] == [30.0, 20.0]        # skips the game he sat out
    assert [r["d"] for r in out["LAL"]] == ["2026-12-18", "2025-01-05"]   # tops up from older seasons

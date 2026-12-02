"""Opt-in adjustment layer: pure maths and the feature flag (database behaviour is in the integration test)."""
import pytest

from app.engine import adjust as adj


def test_flag_defaults_on_with_explicit_kill_switch(monkeypatch):
    # Minutes v2: ON by default; ADJUSTED_PROJECTIONS=0 turns it off.
    monkeypatch.delenv("ADJUSTED_PROJECTIONS", raising=False)
    assert adj.adjusted_enabled()
    monkeypatch.setenv("ADJUSTED_PROJECTIONS", "")   # empty Actions variable still means on
    assert adj.adjusted_enabled()
    for v in ("1", "true", "YES", "on"):
        monkeypatch.setenv("ADJUSTED_PROJECTIONS", v)
        assert adj.adjusted_enabled()
    for v in ("0", "false", "No", "off"):
        monkeypatch.setenv("ADJUSTED_PROJECTIONS", v)
        assert not adj.adjusted_enabled()


def test_elasticity_defaults_are_conservative():
    # Dec 2026 accuracy slice: lower pass-through after 0.7 looked too hot on graded MAE
    assert 0.3 <= adj.NBA_ELASTICITY <= 0.5
    assert 0.45 <= adj.NFL_ELASTICITY <= 0.65
    assert adj.NFL_MAX_FACTOR <= 1.4
    assert adj.NBA_MAX_FACTOR <= 1.4


def test_healthy_roster_is_a_noop():
    out = adj.conditional_multipliers({1: 30.0, 2: 25.0}, {})
    assert all(s.factor == 1.0 and s.p_active == 1.0 for s in out.values())


def test_star_out_lifts_teammates_and_out_player_is_zeroed():
    base = {1: 36.0, 2: 30.0, 3: 28.0, 4: 22.0, 5: 14.0, 6: 8.0}
    out = adj.conditional_multipliers(base, {1: "Out"}, cap=40.0)
    assert out[1].factor == 0.0 and out[1].p_active == 0.0
    assert all(out[k].factor > 1.0 for k in range(2, 7))
    assert out[2].adj <= 40.0
    assert out[2].factor == pytest.approx(out[2].adj / 30.0)            # inside the clip range


def test_questionable_player_keeps_his_own_projection_but_teammates_get_the_expected_bump():
    base = {1: 34.0, 2: 30.0, 3: 26.0, 4: 20.0, 5: 12.0}
    out = adj.conditional_multipliers(base, {1: "Questionable"})
    assert out[1].factor == pytest.approx(1.0) and out[1].p_active == 0.5   # conditional on playing: unchanged
    assert out[2].factor > 1.0
    full_out = adj.conditional_multipliers(base, {1: "Out"})
    assert 1.0 < out[2].factor < full_out[2].factor                          # expected bump is smaller than a certain absence


def test_elasticity_and_clip():
    base = {1: 36.0, 2: 6.0, 3: 30.0, 4: 28.0, 5: 20.0}
    full = adj.conditional_multipliers(base, {1: "Out"}, hi=1.6)
    damp = adj.conditional_multipliers(base, {1: "Out"}, hi=1.6, elasticity=0.5)
    assert damp[3].factor - 1.0 == pytest.approx((full[3].factor - 1.0) / 2) or damp[3].factor < full[3].factor
    assert max(s.factor for s in full.values()) <= 1.6


def test_build_rows_only_scales_requested_stats_and_skips_unchanged():
    shifts = {1: adj.Shift(34.0, 1.2, 1.0, 20.0), 2: adj.Shift(30.0, 1.0, 1.0, 20.0), 3: adj.Shift(0.0, 0.0, 0.0, 0.0)}
    stat_rows = [dict(player_id=1, stat="pts", mean=20.0, lo=12.0, hi=28.0), dict(player_id=1, stat="foo", mean=5.0, lo=None, hi=None),
                 dict(player_id=2, stat="pts", mean=10.0, lo=5.0, hi=15.0), dict(player_id=3, stat="pts", mean=9.0, lo=1.0, hi=2.0)]
    rows = adj.build_rows(7, "NBA", shifts, stat_rows, adj.NBA_SCALED, {1: ("Active", "live_lineup")}, {1: 28.0})
    assert len(rows) == 1
    r = rows[0]
    assert (r["player_id"], r["stat"], r["original_mean"], r["adjusted_mean"], r["factor"]) == (1, "pts", 20.0, 24.0, 1.2)
    assert (r["lo"], r["hi"], r["source"], r["status"]) == (14.4, 33.6, "live_lineup", "Active")


def test_cli_adjust_is_skipped_when_switched_off(monkeypatch):
    import asyncio

    from app import pipeline_v2

    monkeypatch.setenv("ADJUSTED_PROJECTIONS", "0")
    asyncio.run(pipeline_v2.adjust(("NBA",)))      # must return without touching the database


# ---- injury feed gaps: long-term IR players only appear on the team roster ------------------------------------
from app.ingestion import injuries as inj_mod


def _roster(*athletes):
    return {"athletes": [{"position": "offense", "items": list(athletes)}]}


def test_roster_supplies_ir_players_the_injuries_feed_omits():
    body = _roster(
        {"id": "4426515", "displayName": "Puka Nacua", "injuries": [{"date": "2026-11-22T01:25Z", "status": "Injured Reserve"}]},
        {"id": "1", "displayName": "Healthy Guy", "injuries": []},
        {"id": "2", "displayName": "Q Guy", "injuries": [{"status": "Questionable"}]},   # main feed covers these
        {"id": "3", "displayName": "No Key"},
    )
    got = inj_mod.parse_roster_injuries(body, "LAR")
    assert [(g["name"], g["status"], g["team"], g["espn_id"]) for g in got] == [("Puka Nacua", "IR", "LAR", "4426515")]


def test_merge_keeps_primary_and_adds_roster_only_players():
    primary = [dict(espn_id="31360", name="Davante Adams", status="IR"),
               dict(espn_id="9", name="Kenneth Walker III", status="Active")]
    extra = [dict(espn_id="4426515", name="Puka Nacua", status="IR"),
             dict(espn_id="31360", name="Davante Adams", status="IR"),        # duplicate by id
             dict(espn_id=None, name="kenneth walker iii", status="Out")]     # duplicate by name; primary says Active
    merged = inj_mod.merge_injuries(primary, extra)
    assert [m["name"] for m in merged] == ["Davante Adams", "Kenneth Walker III", "Puka Nacua"]
    assert [m["status"] for m in merged if m["name"] == "Kenneth Walker III"] == ["Active"]


def test_ir_receiver_out_sends_targets_to_teammates_in_the_nfl_model():
    base = {1: 0.32, 2: 0.20, 3: 0.14, 4: 0.12, 5: 0.10, 6: 0.07}                  # target shares, player 1 is the WR1
    groups = {1: "WR", 2: "TE", 3: "WR", 4: "WR", 5: "RB", 6: "TE"}
    out = adj.conditional_multipliers(base, {1: "IR"}, groups=groups, cap=adj.NFL_TARGET_CAP,
                                      elasticity=adj.NFL_ELASTICITY, hi=adj.NFL_MAX_FACTOR)
    assert out[1].factor == 0.0
    assert all(out[k].factor > 1.0 for k in range(2, 7))
    assert out[3].factor > out[5].factor                      # same-position teammates absorb more than a RB
    assert max(s.factor for s in out.values()) <= adj.NFL_MAX_FACTOR


def test_backup_back_gets_the_carries_when_the_starter_is_out_but_not_when_he_is_active():
    base = {1: 0.55, 2: 0.30, 3: 0.10}                                              # carry shares: starter, backup, third
    out_case = adj.conditional_multipliers(base, {1: "Out"}, cap=adj.NFL_CARRY_CAP, elasticity=adj.NFL_ELASTICITY, hi=adj.NFL_MAX_FACTOR)
    active = adj.conditional_multipliers(base, {1: "Active"}, cap=adj.NFL_CARRY_CAP, elasticity=adj.NFL_ELASTICITY, hi=adj.NFL_MAX_FACTOR)
    assert out_case[2].factor > 1.2
    assert active[2].factor == 1.0


# ---- scanner: flagged plays use the usage factor -------------------------------------------------------------
import numpy as np

from app.engine import scanner
from app.engine.distributions import fit, prob_over_under
from app.engine.projector import Projection


def _proj(mean=4.0):
    d = fit("negbin", mean, (1.6 * mean) ** 0.5)
    return Projection(player_id=1, game_id=1, market_key="player_receptions", dist=d, mean=d.mean, std=d.std,
                      sample_size=8, history=np.array([3, 4, 5, 4, 6, 3, 4, 5.0]), weights=np.ones(8), inputs={})


def test_usage_factor_moves_the_mean_and_the_over_probability():
    p = _proj()
    over_before = prob_over_under(p.dist, 4.5)[0]
    assert scanner.apply_usage_factor(p, 1.3)
    assert p.mean == pytest.approx(4.0 * 1.3, rel=0.02)
    assert prob_over_under(p.dist, 4.5)[0] > over_before + 0.05
    assert p.inputs["usage_factor"] == 1.3 and any("USAGE UP" in f for f in p.flags)
    assert p.probs(4.5)["over"] > over_before                      # the history blend follows the shifted mean too


def test_usage_factor_ignores_missing_or_tiny_changes():
    for f in (None, 0, 1.0, 1.005):
        p = _proj()
        assert not scanner.apply_usage_factor(p, f)
        assert p.mean == pytest.approx(_proj().mean) and not p.flags


def test_nba_gets_half_strength():
    assert scanner.USAGE_FACTOR_POWER["NBA"] == 0.5 and scanner.USAGE_FACTOR_POWER["NFL"] == 1.0


def test_quarterbacks_do_not_absorb_vacated_carries_but_do_share_targets():
    mine = [("rb1", "RB", 3, 18), ("rb2", "RB", 2, 7), ("qb", "QB", 0, 6), ("wr", "WR", 9, 1)]
    carries = {m[0] for m in adj.usage_pool(mine, 3)}
    targets = {m[0] for m in adj.usage_pool(mine, 2)}
    assert carries == {"rb1", "rb2", "wr"}
    assert targets == {"rb1", "rb2", "qb", "wr"}

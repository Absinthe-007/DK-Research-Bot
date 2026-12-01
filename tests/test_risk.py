from datetime import datetime, timedelta, timezone

from app.engine.risk import game_risk, pick_news, team_flags

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def r(p, st, pos):
    return {"player": p, "status": st, "pos": pos}


def test_qb_out_is_high():
    f = team_flags("NFL", [r("A Qb", "Out", "QB")])
    assert f[0]["level"] == "high" and "backup" in f[0]["text"]


def test_qb_questionable_is_medium():
    assert team_flags("NFL", [r("A Qb", "Questionable", "QB")])[0]["level"] == "med"


def test_unit_needs_three():
    assert team_flags("NFL", [r("T1", "Out", "OT"), r("G1", "Doubtful", "G")]) == []
    f = team_flags("NFL", [r("T1", "Out", "OT"), r("G1", "Doubtful", "G"), r("C1", "Out", "C")])
    assert f and f[0]["text"].startswith("OL") and f[0]["level"] == "med"


def test_ir_and_backup_qb_ignored():
    rows = [dict(r("Backup", "Out", "QB"), player_id=2), dict(r("Starter", "Questionable", "QB"), player_id=1),
            r("a", "IR", "OT"), r("b", "IR", "OT"), r("c", "IR", "OT")]
    f = team_flags("NFL", rows, starter_id=1)
    assert len(f) == 1 and "Starter" in f[0]["text"] and f[0]["level"] == "med"


def test_nba_two_out():
    assert team_flags("NBA", [r("a", "Out", "G"), r("b", "Out", "F")])[0]["level"] == "med"


def test_upset_watch_when_favourite_hurt():
    g = {"home": "KC", "away": "LAR", "lines": {"spread": -3.0}}
    inj = {"KC": [r("Q", "Out", "QB"), r("T", "Out", "OT"), r("G", "Out", "G"), r("C", "Out", "C")]}
    out = game_risk("NFL", g, inj)
    assert out["upset_watch"] and out["fav"] == "KC" and out["level"] == "high"


def test_no_upset_watch_without_lines():
    g = {"home": "KC", "away": "LAR", "lines": None}
    assert not game_risk("NFL", g, {"KC": [r("Q", "Out", "QB")]})["upset_watch"]


def test_pick_news_filters_old_and_irrelevant():
    items = [
        {"headline": "QB ruled out Sunday", "published": (NOW - timedelta(hours=5)).isoformat(), "links": {"web": {"href": "u"}}},
        {"headline": "Team unveils new jerseys", "published": NOW.isoformat()},
        {"headline": "Old injury story", "published": (NOW - timedelta(days=9)).isoformat()},
        {"headline": "QB ruled out Sunday", "published": NOW.isoformat()},
    ]
    out = pick_news(items, "KC", now=NOW)
    assert len(out) == 1 and out[0]["u"] == "u"

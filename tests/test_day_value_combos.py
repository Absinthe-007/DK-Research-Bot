from app.engine.kalshi_combos import (
    build_day_combos_from_board,
    et_day_key,
    et_day_label,
    _value_score,
)


def test_et_day_uses_eastern_tipoff():
    # 7pm ET Wed Dec 2 = 00:00 UTC Dec 3
    assert et_day_key("2026-12-03T00:00:00+00:00") == "2026-12-02"
    assert "Dec" in et_day_label("2026-12-03T00:00:00+00:00")
    assert "2" in et_day_label("2026-12-03T00:00:00+00:00")


def test_value_score_prefers_mid_band_over_chalk():
    mid = _value_score({"p": 0.62, "threshold": 25, "mean": 27})
    chalk = _value_score({"p": 0.92, "threshold": 15, "mean": 28})
    assert mid > chalk


def test_day_cards_from_tiny_board():
    board = {
        "generated_at": "2026-12-02T00:00:00+00:00",
        "sports": {
            "NBA": {
                "games": [
                    {
                        "id": 1,
                        "away": "NY",
                        "home": "MIL",
                        "start_time": "2026-12-03T00:00:00+00:00",
                    },
                    {
                        "id": 2,
                        "away": "BKN",
                        "home": "OKC",
                        "start_time": "2026-12-03T01:00:00+00:00",
                    },
                ],
                "players": [
                    {
                        "id": 10,
                        "g": 1,
                        "name": "Karl-Anthony Towns",
                        "team": "NY",
                        "status": "Active",
                        "s": {"reb": [14.8, 10.0, 19.0], "pts": [24.0, 18.0, 30.0]},
                    },
                    {
                        "id": 11,
                        "g": 2,
                        "name": "Shai Gilgeous-Alexander",
                        "team": "OKC",
                        "status": "Active",
                        "s": {"ast": [6.4, 4.0, 9.0], "pts": [32.0, 24.0, 40.0]},
                    },
                ],
            },
            "NFL": {"games": [], "players": []},
        },
    }
    out = build_day_combos_from_board(board)
    assert out["cards"]
    card = out["cards"][0]
    assert card["kind"] == "day_value"
    assert card["sport"] == "NBA"
    assert len(card["legs"]) >= 2
    assert card["joint_p"] > 0

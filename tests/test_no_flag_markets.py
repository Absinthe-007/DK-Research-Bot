from app.config import Settings


def test_assists_threes_and_losing_combos_not_flagged_by_default():
    s = Settings()
    for mk in (
        "player_assists",
        "player_threes",
        "player_points_assists",
        "player_points_rebounds",
        "player_points_rebounds_assists",
        "player_pass_attempts",
        "player_rush_yds",
        "player_rush_attempts",
    ):
        assert mk in s.no_flag_markets
    assert "player_points" not in s.no_flag_markets
    assert "player_reception_yds" not in s.no_flag_markets


def test_preferred_markets_get_lower_edge_bar():
    s = Settings()
    assert s.edge_threshold_for("player_points") == s.preferred_edge_threshold
    assert s.edge_threshold_for("player_reception_yds") == s.preferred_edge_threshold
    assert s.edge_threshold_for("player_receptions") == s.preferred_edge_threshold
    assert s.edge_threshold_for("player_rebounds") == s.edge_threshold
    assert s.min_honest_edge == 0.02

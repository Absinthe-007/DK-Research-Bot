from app.config import Settings


def test_assists_and_threes_not_flagged_by_default():
    s = Settings()
    assert "player_assists" in s.no_flag_markets
    assert "player_threes" in s.no_flag_markets
    assert "player_points" not in s.no_flag_markets

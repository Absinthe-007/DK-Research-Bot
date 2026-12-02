"""NFL team-script volume from DK total/spread."""
import pytest

from app.engine import nfl_volume as NV


def test_implied_team_points_favourite_gets_more():
    team, opp = NV.implied_team_points(48.0, -6.0)
    assert team == pytest.approx(27.0)
    assert opp == pytest.approx(21.0)
    assert team + opp == pytest.approx(48.0)


def test_team_script_trailing_side_passes_more():
    dog = NV.team_script(48.0, 7.0)
    fav = NV.team_script(48.0, -7.0)
    assert dog is not None and fav is not None
    assert dog.pass_rate > fav.pass_rate
    assert 55.0 <= dog.plays <= 75.0


def test_team_script_none_without_total():
    assert NV.team_script(None, -3.0) is None
    assert NV.team_script(0.0, -3.0) is None


def test_volume_factors_scale_pass_and_rush():
    # High total + dog script → more pass attempts than a low-total favourite
    high = NV.team_script(54.0, 3.5)
    low = NV.team_script(38.0, -7.0)
    hi = NV.volume_factors(high, team_pass_att_avg=34.0, team_rush_att_avg=26.0)
    lo = NV.volume_factors(low, team_pass_att_avg=34.0, team_rush_att_avg=26.0)
    assert hi["pass_attempts"] > lo["pass_attempts"]
    assert 0.80 <= hi["pass_attempts"] <= 1.25
    assert 0.80 <= lo["carries"] <= 1.25
    assert hi["targets"] == hi["pass_attempts"]
    assert NV.volume_factors(None, 30.0, 25.0) == {}


def test_usage_share_and_allocate():
    assert NV.usage_share(8.0, 32.0) == pytest.approx(0.25)
    assert NV.usage_share(8.0, 0.0) is None
    assert NV.allocate_share(34.0, 0.25) == pytest.approx(8.5)
    blended = NV.blend_usage_mean(7.0, 9.0, weight=0.5)
    assert blended == pytest.approx(8.0)

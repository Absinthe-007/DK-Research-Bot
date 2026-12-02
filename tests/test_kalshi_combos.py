from app.engine.kalshi_combos import (
    combo_buy_url,
    hit_prob,
    kalshi_team,
    player_code,
    prop_buy_url,
    prop_tickers,
)


def test_kalshi_team_aliases():
    assert kalshi_team("NO") == "NOP"
    assert kalshi_team("NY") == "NYK"
    assert kalshi_team("JAX") == "JAC"
    assert kalshi_team("BOS") == "BOS"


def test_player_code_matches_kalshi_samples():
    assert player_code("Nikola Jokic", 15) == "NJOKIC15"
    assert player_code("Shai Gilgeous-Alexander", 2) == "SGILGEOUSALEXANDER2"
    assert player_code("Wendell Carter Jr.", 34) == "WCARTER34"
    assert player_code("Karl-Anthony Towns", 32) == "KTOWNS32"
    assert player_code("OG Anunoby", 8) == "OANUNOBY8"
    assert player_code("Trey Murphy III", 25) == "TMURPHY25"


def test_hit_prob_monotone():
    soft = hit_prob(28, 20, 36, 15)
    hard = hit_prob(28, 20, 36, 35)
    assert soft > hard
    assert 0.0 < hard < soft < 1.0


def test_prop_buy_url_shape():
    url = prop_buy_url(
        "NBA", "kxnbapts", "nba-player-points", "26DEC02",
        "DEN", "PHI", "DEN", "NJOKIC15", 25,
    )
    assert "kxnbapts-26dec02denphi" in url
    assert "KXNBAPTS-26DEC02DENPHI-DENNJOKIC15-25" in url
    assert "orderSide=yes" in url


def test_prop_tickers_and_combo_url():
    et, mt = prop_tickers("kxnbapra", "26DEC02", "BKN", "OKC", "OKC", "SGILGEOUSALEXANDER2", 40)
    assert et == "KXNBAPRA-26DEC02BKNOKC"
    assert mt == "KXNBAPRA-26DEC02BKNOKC-OKCSGILGEOUSALEXANDER2-40"
    url = combo_buy_url("KXMVESPORTSMULTIGAMEEXTENDED-S2026ABC", "KXMVESPORTSMULTIGAMEEXTENDED-S2026ABC-123")
    assert "kxmvesportsmultigameextended" in url
    assert "orderSide=yes" in url
    assert "marketTicker=KXMVESPORTSMULTIGAMEEXTENDED-S2026ABC-123" in url

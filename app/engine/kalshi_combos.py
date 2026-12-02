"""
Build Kalshi combo cards from board projections.

Kalshi player props are milestone YES contracts (e.g. 25+ points). We rank by the
model's implied hit chance and deep-link each leg with YES pre-selected. The user
still confirms the order on Kalshi.
"""
from __future__ import annotations

import logging
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

TEAM = {
    "NO": "NOP", "SA": "SAS", "NY": "NYK", "GS": "GSW",
    "WSH": "WAS", "UTAH": "UTA", "JAX": "JAC", "LA": "LAR",
}

# series_key, path slug, milestone ladder (inclusive "N+")
NBA_MARKETS = {
    "pts": ("kxnbapts", "nba-player-points", (10, 15, 20, 25, 30, 35, 40)),
    "reb": ("kxnbareb", "nba-player-rebounds", (4, 6, 8, 10, 12, 14, 16)),
    "ast": ("kxnbaast", "nba-player-assists", (2, 4, 6, 8, 10, 12)),
    "pra": ("kxnbapra", "nba-player-points--rebounds--assists", (20, 25, 30, 35, 40)),
}
NFL_MARKETS = {
    "pass_yds": ("kxnflpassyds", "pro-football-passing-yards", (175, 200, 225, 250, 275, 300)),
    "rec_yds": ("kxnflrecyds", "pro-football-receiving-yards", (10, 15, 20, 30, 40, 50, 60, 70, 80)),
    "receptions": ("kxnflrec", "pro-football-player-receptions", (2, 3, 4, 5, 6, 7, 8)),
}

OUT = {"Out", "IR", "PUP", "Suspended", "Doubtful"}
FORCE_OUT = {
    "alex caruso", "puka nacua", "jalen duren", "chet holmgren",
    "jaylin williams", "cason wallace",
}


def kalshi_team(abbr: str) -> str:
    return TEAM.get(abbr, abbr)


def et_stamp(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET)
    return f"{dt.strftime('%y')}{dt.strftime('%b').upper()}{dt.strftime('%d')}"


def nfl_bucket(iso: str) -> str:
    wd = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET).strftime("%a")
    if wd == "Thu":
        return "TNF"
    if wd == "Mon":
        return "MNF"
    if wd in ("Sun", "Sat"):
        return "SUN"
    return "OTHER"


def player_code(name: str, jersey: str | int | None) -> str | None:
    if jersey is None or jersey == "":
        return None
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.replace("'", "").replace(".", "")
    parts = name.split()
    while parts and parts[-1].lower().rstrip(".") in ("jr", "sr", "ii", "iii", "iv", "v"):
        parts.pop()
    if not parts:
        return None
    fi = parts[0].split("-")[0][:1]
    last = re.sub(r"[^A-Za-z]", "", parts[-1]).upper()
    j = str(jersey).lstrip("0")
    if not j:
        j = "0"
    return f"{fi.upper()}{last}{j}"


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def hit_prob(mean: float, lo: float, hi: float, threshold: int) -> float:
    """P(stat >= threshold) from a rough normal fit to the projected range."""
    sd = max((hi - lo) / 2.563, 0.75)
    # continuity correction: milestone T+ settles on integer T
    return max(0.0, min(1.0, 1.0 - _phi(((threshold - 0.5) - mean) / sd)))


def espn_id_from_img(img: str | None) -> str | None:
    if not img:
        return None
    m = re.search(r"/full/(\d+)\.png", img)
    return m.group(1) if m else None


COLLECTION = "KXMVESPORTSMULTIGAMEEXTENDED-R"
COMBO_SERIES_SLUG = "mve-sport-mutli-game"  # Kalshi's live path slug (spelling as on site)


def prop_tickers(series: str, stamp: str, away: str, home: str,
                 team: str, code: str, threshold: int) -> tuple[str, str]:
    pair = f"{away}{home}"
    event_ticker = f"{series.upper()}-{stamp}{pair}"
    market_ticker = f"{event_ticker}-{team}{code}-{threshold}"
    return event_ticker, market_ticker


def prop_buy_url(sport: str, series: str, slug: str, stamp: str, away: str, home: str,
                 team: str, code: str, threshold: int) -> str:
    event_ticker, market_ticker = prop_tickers(series, stamp, away, home, team, code, threshold)
    event = event_ticker.lower()
    return (
        f"https://kalshi.com/markets/{series}/{slug}/{event}"
        f"?marketTicker={market_ticker}&orderSide=yes"
    )


def game_tickers(sport: str, stamp: str, away: str, home: str, pick: str) -> tuple[str, str]:
    series = "KXNFLGAME" if sport == "NFL" else "KXNBAGAME"
    pair = f"{away}{home}"
    event_ticker = f"{series}-{stamp}{pair}"
    market_ticker = f"{event_ticker}-{pick}"
    return event_ticker, market_ticker


def game_buy_url(sport: str, stamp: str, away: str, home: str, pick: str) -> str:
    series = "kxnflgame" if sport == "NFL" else "kxnbagame"
    slug = "nfl-game" if sport == "NFL" else "nba-game"
    event_ticker, market_ticker = game_tickers(sport, stamp, away, home, pick)
    return (
        f"https://kalshi.com/markets/{series}/{slug}/{event_ticker.lower()}"
        f"?marketTicker={market_ticker}&orderSide=yes"
    )


def combo_buy_url(event_ticker: str, market_ticker: str) -> str:
    return (
        f"https://kalshi.com/markets/kxmvesportsmultigameextended/{COMBO_SERIES_SLUG}/"
        f"{event_ticker.lower()}?marketTicker={market_ticker}&orderSide=yes"
    )


def fetch_combo_eligible_events() -> set[str]:
    """Event tickers currently allowed in the sports multi-game combo collection."""
    import json as _json
    import urllib.request

    url = (
        "https://api.elections.kalshi.com/trade-api/v2/"
        f"multivariate_event_collections/{COLLECTION}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "DK-Research-Bot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = _json.loads(r.read().decode())
        mc = data.get("multivariate_contract") or {}
        return set(mc.get("associated_event_tickers") or [])
    except Exception as e:
        log.warning("combo eligibility fetch failed: %s", e)
        return set()


def _candidate_rows(sport: str, games: list[dict], players: list[dict],
                    jerseys: dict[int, str]) -> list[dict[str, Any]]:
    markets = NBA_MARKETS if sport == "NBA" else NFL_MARKETS
    gmap = {g["id"]: g for g in games}
    rows: list[dict[str, Any]] = []
    for p in players:
        g = gmap.get(p.get("g"))
        if not g or p.get("team") not in (g["home"], g["away"]):
            continue
        name = p.get("name") or ""
        if name.lower() in FORCE_OUT:
            continue
        status = p.get("status") or ""
        if status in OUT:
            continue
        jersey = jerseys.get(p.get("id"))
        code = player_code(name, jersey)
        if not code:
            continue
        team = kalshi_team(p["team"])
        away, home = kalshi_team(g["away"]), kalshi_team(g["home"])
        stamp = et_stamp(g["start_time"])
        s = p.get("s") or {}
        for stat, (series, slug, ladder) in markets.items():
            proj = s.get(stat)
            if not proj:
                continue
            mean, lo, hi = float(proj[0]), float(proj[1]), float(proj[2])
            # Skip soft juice milestones that are almost automatic.
            min_thr = {
                "ast": 4, "reb": 6, "pts": 15, "pra": 20,
                "receptions": 3, "rec_yds": 20, "pass_yds": 200,
            }.get(stat, ladder[0])
            for thr in ladder:
                if thr < min_thr:
                    continue
                # need mean to clear the milestone with some room
                if mean < thr - 0.25:
                    continue
                p_hit = hit_prob(mean, lo, hi, thr)
                if p_hit < 0.40:
                    continue
                event_ticker, market_ticker = prop_tickers(
                    series, stamp, away, home, team, code, thr
                )
                rows.append({
                    "kind": "prop",
                    "sport": sport,
                    "bucket": nfl_bucket(g["start_time"]) if sport == "NFL" else "NBA",
                    "player": name,
                    "team": p["team"],
                    "kalshi_team": team,
                    "stat": stat,
                    "threshold": thr,
                    "side": "yes",
                    "label": f"{name} {thr}+ {stat}",
                    "game": f"{g['away']}@{g['home']}",
                    "start": g["start_time"],
                    "mean": round(mean, 2),
                    "p": round(p_hit, 4),
                    "event_ticker": event_ticker,
                    "market_ticker": market_ticker,
                    "url": prop_buy_url(sport, series, slug, stamp, away, home, team, code, thr),
                })
    return rows


def _winner_rows(sport: str, games: list[dict]) -> list[dict[str, Any]]:
    rows = []
    for g in games:
        w = g.get("win") or {}
        if not w.get("pick"):
            continue
        side = w["pick"]
        team = g[side]
        p = float(w[side])
        away, home = kalshi_team(g["away"]), kalshi_team(g["home"])
        stamp = et_stamp(g["start_time"])
        pick = kalshi_team(team)
        event_ticker, market_ticker = game_tickers(sport, stamp, away, home, pick)
        rows.append({
            "kind": "ml",
            "sport": sport,
            "bucket": nfl_bucket(g["start_time"]) if sport == "NFL" else "NBA",
            "player": team,
            "team": team,
            "kalshi_team": pick,
            "stat": "winner",
            "threshold": None,
            "side": "yes",
            "label": f"{team} to win",
            "game": f"{g['away']}@{g['home']}",
            "start": g["start_time"],
            "mean": None,
            "p": round(p, 4),
            "event_ticker": event_ticker,
            "market_ticker": market_ticker,
            "url": game_buy_url(sport, stamp, away, home, pick),
        })
    return rows


def _best_milestone_per_player(rows: list[dict], *, min_p: float, max_p: float = 0.97) -> list[dict]:
    """For each player, keep the hardest milestone still inside the probability band."""
    best: dict[str, dict] = {}
    for r in rows:
        if not (min_p <= r["p"] <= max_p):
            continue
        # prefer higher thresholds; break ties with higher p
        key = (r.get("player") or "").lower()
        thr = r.get("threshold") if r.get("threshold") is not None else -1
        cur = best.get(key)
        if cur is None or thr > (cur.get("threshold") or -1) or (
            thr == (cur.get("threshold") or -1) and r["p"] > cur["p"]
        ):
            best[key] = r
    return list(best.values())


def _best_per_event(rows: list[dict], *, min_p: float, max_p: float = 0.97) -> list[dict]:
    """One leg per Kalshi event_ticker — required for multi-game combo tickets."""
    best: dict[str, dict] = {}
    for r in rows:
        if not (min_p <= r["p"] <= max_p):
            continue
        et = r.get("event_ticker") or ""
        if not et:
            continue
        thr = r.get("threshold") if r.get("threshold") is not None else -1
        cur = best.get(et)
        if cur is None or r["p"] > cur["p"] or (
            r["p"] == cur["p"] and thr > (cur.get("threshold") or -1)
        ):
            best[et] = r
    return list(best.values())


def _diversify(rows: list[dict], n: int, *, max_per_player: int = 1, max_per_game: int = 2,
               max_per_event: int = 1, sort_key=None) -> list[dict]:
    """Pick legs for a Kalshi multi-game combo: at most one market per event_ticker."""
    keyfn = sort_key or (lambda x: -x["p"])
    out, seen_p, seen_g, seen_e = [], {}, {}, {}
    for r in sorted(rows, key=keyfn):
        pk = (r.get("player") or "").lower()
        et = r.get("event_ticker") or ""
        if seen_p.get(pk, 0) >= max_per_player:
            continue
        if et and seen_e.get(et, 0) >= max_per_event:
            continue
        if seen_g.get(r["game"], 0) >= max_per_game:
            continue
        out.append(r)
        seen_p[pk] = seen_p.get(pk, 0) + 1
        seen_g[r["game"]] = seen_g.get(r["game"], 0) + 1
        if et:
            seen_e[et] = seen_e.get(et, 0) + 1
        if len(out) >= n:
            break
    return out


def _card(title: str, sub: str, legs: list[dict]) -> dict:
    return {
        "title": title,
        "sub": sub,
        "collection": COLLECTION,
        "legs": [
            {
                "kind": r["kind"],
                "label": r["label"],
                "player": r["player"],
                "team": r["team"],
                "stat": r["stat"],
                "threshold": r["threshold"],
                "game": r["game"],
                "p": r["p"],
                "mean": r["mean"],
                "side": r.get("side") or "yes",
                "event_ticker": r.get("event_ticker"),
                "market_ticker": r.get("market_ticker"),
                "url": r["url"],
            }
            for r in legs
        ],
    }


def _eligible(rows: list[dict], allowed: set[str]) -> list[dict]:
    if not allowed:
        return rows
    return [r for r in rows if r.get("event_ticker") in allowed]


def build_combos_sync(board: dict) -> dict:
    """Sync jersey fetch for one-shot scripts (no event loop)."""
    import json as _json
    import urllib.request

    jerseys: dict[int, str] = {}
    uniq = {}
    for sport in ("NBA", "NFL"):
        for p in (board.get("sports") or {}).get(sport, {}).get("players") or []:
            if p.get("id") is not None and p.get("img"):
                uniq[p["id"]] = (sport, p)

    def fetch(pid: int, sport: str, p: dict):
        eid = espn_id_from_img(p.get("img"))
        if not eid:
            return
        path = "basketball/nba" if sport == "NBA" else "football/nfl"
        url = f"https://site.web.api.espn.com/apis/common/v3/sports/{path}/athletes/{eid}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                data = _json.loads(r.read().decode())
            j = (data.get("athlete") or {}).get("jersey")
            if j is not None and str(j) != "":
                jerseys[pid] = str(j)
        except Exception:
            return

    with ThreadPoolExecutor(10) as ex:
        futs = [ex.submit(fetch, pid, sport, p) for pid, (sport, p) in uniq.items()]
        for f in as_completed(futs):
            f.result()

    allowed = fetch_combo_eligible_events()

    # reuse async builder pieces without jersey refetch
    cards: list[dict] = []
    for sport in ("NBA", "NFL"):
        S = (board.get("sports") or {}).get(sport) or {}
        games = S.get("games") or []
        players = S.get("players") or []
        props = _eligible(_candidate_rows(sport, games, players, jerseys), allowed)
        winners = _eligible(_winner_rows(sport, games), allowed)
        # Safer = hardest milestone still ≥ ~70% model hit chance, then rank by p.
        # Price = hardest milestone in the ~48–68% band.
        # Kalshi multi-game combos allow one market per event_ticker.
        if sport == "NBA":
            safe = _best_per_event(props, min_p=0.70, max_p=0.93)
            odds = _best_per_event(props, min_p=0.48, max_p=0.68)
            cards.append(_card(
                "NBA props · highest hit chance",
                "Hardest Kalshi milestone still ≥70% · Open builds one combo ticket",
                _diversify(safe, 6, max_per_game=1,
                           sort_key=lambda x: (-x["p"], -(x.get("threshold") or 0))),
            ))
            cards.append(_card(
                "NBA props · better price",
                "Hardest milestone in the 48–68% band · one leg per Kalshi event",
                _diversify(odds, 6, max_per_game=1,
                           sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
            ))
            cards.append(_card(
                "NBA winners · backup",
                "Game winners as a multi-game combo",
                _diversify(winners, 6, max_per_game=1),
            ))
        else:
            for bucket, title, n in (
                ("TNF", "TNF props · highest hit chance", 4),
                ("SUN", "Sunday props · highest hit chance", 6),
                ("MNF", "MNF props · highest hit chance", 4),
            ):
                bucket_props = [r for r in props if r["bucket"] == bucket]
                bucket_winners = [r for r in winners if r["bucket"] == bucket]
                # One market per event_ticker so Kalshi accepts the combo.
                # Single-game slates (TNF/MNF) mix series (rec/pass/rush/ML).
                pool = _best_per_event(bucket_props, min_p=0.68, max_p=0.93)
                legs = _diversify(
                    pool, n,
                    max_per_game=8 if bucket != "SUN" else 2,
                    sort_key=lambda x: (-x["p"], -(x.get("threshold") or 0)),
                )
                if len(legs) < 2:
                    mix = _best_per_event(bucket_props + bucket_winners, min_p=0.55, max_p=0.97)
                    legs = _diversify(
                        mix, n,
                        max_per_game=8,
                        sort_key=lambda x: (-x["p"], -(x.get("threshold") or 0)),
                    )
                cards.append(_card(
                    title,
                    f"{bucket} · Open builds one Kalshi combo ticket",
                    legs,
                ))
            sun_odds = _best_per_event(
                [r for r in props if r["bucket"] == "SUN"], min_p=0.48, max_p=0.68
            )
            cards.append(_card(
                "Sunday props · better price",
                "Closer milestones · one combo ticket",
                _diversify(sun_odds, 6, max_per_game=1,
                           sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
            ))

    return {
        "generated_at": board.get("generated_at"),
        "collection": COLLECTION,
        "note": "Highest-probability Kalshi milestone props from DK projections. Open builds one multi-leg combo ticket on Kalshi; confirm there.",
        "cards": cards,
        "jersey_count": len(jerseys),
        "eligible_events": len(allowed),
    }

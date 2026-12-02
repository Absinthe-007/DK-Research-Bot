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


def et_day_key(iso: str) -> str:
    """Calendar day in US/Eastern for tipoff (slate day fans care about)."""
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET).strftime("%Y-%m-%d")


def et_day_label(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ET)
    # Wed Dec 3 — no leading zero on day
    return f"{dt.strftime('%a')} {dt.strftime('%b')} {dt.day}"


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
        code = player_code(name, jersey) if jersey is not None else None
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
                if code:
                    event_ticker, market_ticker = prop_tickers(
                        series, stamp, away, home, team, code, thr
                    )
                    url = prop_buy_url(sport, series, slug, stamp, away, home, team, code, thr)
                else:
                    # Lists / day cards still work; Kalshi deep-links need a jersey.
                    event_ticker = f"{series.upper()}-{stamp}{away}{home}"
                    market_ticker = None
                    url = None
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
                    "url": url,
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
               max_per_event: int = 1, max_per_stat: int | None = None, sort_key=None) -> list[dict]:
    """Pick legs for a Kalshi multi-game combo: at most one market per event_ticker."""
    keyfn = sort_key or (lambda x: -x["p"])
    out, seen_p, seen_g, seen_e, seen_s = [], {}, {}, {}, {}
    for r in sorted(rows, key=keyfn):
        pk = (r.get("player") or "").lower()
        et = r.get("event_ticker") or ""
        st = r.get("stat") or ""
        if seen_p.get(pk, 0) >= max_per_player:
            continue
        if et and seen_e.get(et, 0) >= max_per_event:
            continue
        if seen_g.get(r["game"], 0) >= max_per_game:
            continue
        if max_per_stat is not None and seen_s.get(st, 0) >= max_per_stat:
            continue
        out.append(r)
        seen_p[pk] = seen_p.get(pk, 0) + 1
        seen_g[r["game"]] = seen_g.get(r["game"], 0) + 1
        seen_s[st] = seen_s.get(st, 0) + 1
        if et:
            seen_e[et] = seen_e.get(et, 0) + 1
        if len(out) >= n:
            break
    return out


def _card(title: str, sub: str, legs: list[dict], *, sport: str | None = None,
          day: str | None = None, kind: str | None = None,
          joint_p: float | None = None, fair_payout: float | None = None) -> dict:
    out = {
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
                "url": r.get("url"),
            }
            for r in legs
        ],
    }
    if sport:
        out["sport"] = sport
    if day:
        out["day"] = day
    if kind:
        out["kind"] = kind
    if joint_p is not None:
        out["joint_p"] = round(joint_p, 4)
    if fair_payout is not None:
        out["fair_payout"] = round(fair_payout, 2)
    return out


def _value_score(r: dict) -> float:
    """Higher = pays better while still reasonably likely (model view).

    Favors the mid band (~55–70%) and harder milestones vs. chalk soft floors.
    """
    p = float(r["p"])
    # Peak around 0.62; steep drop below 0.48 / above 0.78
    band = math.exp(-((p - 0.62) ** 2) / (2 * 0.08 ** 2))
    thr = float(r.get("threshold") or 0)
    mean = float(r.get("mean") or thr or 1)
    hardness = min(1.35, thr / max(mean, 0.5))  # closer to mean = juicier milestone
    return band * (0.55 + 0.45 * hardness) * p


def _joint(legs: list[dict]) -> float:
    j = 1.0
    for r in legs:
        j *= float(r["p"])
    return j


def _hardest_per_event(rows: list[dict], *, min_p: float, max_p: float = 0.97) -> list[dict]:
    """One leg per Kalshi event — hardest milestone still inside the probability band."""
    best: dict[str, dict] = {}
    for r in rows:
        if not (min_p <= r["p"] <= max_p):
            continue
        et = r.get("event_ticker") or ""
        if not et:
            continue
        thr = r.get("threshold") if r.get("threshold") is not None else -1
        cur = best.get(et)
        if cur is None or thr > (cur.get("threshold") or -1) or (
            thr == (cur.get("threshold") or -1) and r["p"] > cur["p"]
        ):
            best[et] = r
    return list(best.values())


def _day_value_cards(sport: str, props: list[dict], *, target_legs: int = 4) -> list[dict]:
    """One 'pays well / might hit' combo per Eastern calendar day with games."""
    by_day: dict[str, list[dict]] = {}
    labels: dict[str, str] = {}
    for r in props:
        start = r.get("start")
        if not start:
            continue
        day = et_day_key(start)
        by_day.setdefault(day, []).append(r)
        labels[day] = et_day_label(start)

    cards: list[dict] = []
    for day in sorted(by_day):
        day_props = by_day[day]
        # Mid-band value: hardest milestone still ~likely — juicier than chalk floors.
        pool = _hardest_per_event(day_props, min_p=0.52, max_p=0.72)
        if len(pool) < 2:
            pool = _hardest_per_event(day_props, min_p=0.48, max_p=0.78)
        n_games = len({r["game"] for r in day_props})
        # Multi-game days: one leg per game. TNF/MNF: several series from the same game.
        if n_games >= 4:
            n, max_per_game = min(target_legs, n_games), 1
        elif n_games >= 2:
            n, max_per_game = min(target_legs, max(3, n_games)), 2
        else:
            n, max_per_game = min(target_legs, 3), 4
        legs = _diversify(
            pool, n,
            max_per_game=max_per_game,
            max_per_stat=2 if n_games >= 4 else None,
            sort_key=lambda x: (-_value_score(x), -(x.get("threshold") or 0), -x["p"]),
        )
        # If stat cap left us thin, refill without it.
        if len(legs) < min(2, n):
            legs = _diversify(
                pool, n,
                max_per_game=max_per_game,
                sort_key=lambda x: (-_value_score(x), -(x.get("threshold") or 0), -x["p"]),
            )
        if len(legs) < 2:
            continue
        joint = _joint(legs)
        payout = (1.0 / joint) if joint > 0 else None
        label = labels[day]
        cards.append(_card(
            f"{label} · value combo",
            f"{sport} · mid-band milestones · model joint ~{joint:.0%} · fair ≈{payout:.1f}× if independent",
            legs,
            sport=sport,
            day=day,
            kind="day_value",
            joint_p=joint,
            fair_payout=payout,
        ))
    return cards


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
    day_cards: list[dict] = []
    for sport in ("NBA", "NFL"):
        S = (board.get("sports") or {}).get(sport) or {}
        games = S.get("games") or []
        players = S.get("players") or []
        props = _eligible(_candidate_rows(sport, games, players, jerseys), allowed)
        winners = _eligible(_winner_rows(sport, games), allowed)
        # Per game-day: one mid-band "pays well / might hit" combo.
        day_cards.extend(_day_value_cards(sport, props, target_legs=4))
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
                sport=sport,
            ))
            cards.append(_card(
                "NBA props · better price",
                "Hardest milestone in the 48–68% band · one leg per Kalshi event",
                _diversify(odds, 6, max_per_game=1,
                           sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
                sport=sport,
            ))
            cards.append(_card(
                "NBA winners · backup",
                "Game winners as a multi-game combo",
                _diversify(winners, 6, max_per_game=1),
                sport=sport,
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
                    sport=sport,
                ))
            sun_odds = _best_per_event(
                [r for r in props if r["bucket"] == "SUN"], min_p=0.48, max_p=0.68
            )
            cards.append(_card(
                "Sunday props · better price",
                "Closer milestones · one combo ticket",
                _diversify(sun_odds, 6, max_per_game=1,
                           sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
                sport=sport,
            ))

    # Day value cards first so the board leads with one combo per slate day.
    return {
        "generated_at": board.get("generated_at"),
        "collection": COLLECTION,
        "note": "Per game-day value combos (mid-band milestones) plus high-hit and better-price lists from DK projections. Research tool, not advice.",
        "cards": day_cards + cards,
        "jersey_count": len(jerseys),
        "eligible_events": len(allowed),
    }


def build_day_combos_from_board(board: dict, *, fetch_jerseys: bool = False) -> dict:
    """Fast path: day value cards (+ optional full cards) without live jersey scrape."""
    if fetch_jerseys:
        return build_combos_sync(board)
    cards: list[dict] = []
    for sport in ("NBA", "NFL"):
        S = (board.get("sports") or {}).get(sport) or {}
        games = S.get("games") or []
        players = S.get("players") or []
        props = _candidate_rows(sport, games, players, jerseys={})
        cards.extend(_day_value_cards(sport, props, target_legs=4))
    return {
        "generated_at": board.get("generated_at"),
        "collection": COLLECTION,
        "note": "Per game-day value combos from DK projections (mid-band milestones). Research tool, not advice.",
        "cards": cards,
        "jersey_count": 0,
        "eligible_events": 0,
    }

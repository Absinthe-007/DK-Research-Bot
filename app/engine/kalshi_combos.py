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


def prop_buy_url(sport: str, series: str, slug: str, stamp: str, away: str, home: str,
                 team: str, code: str, threshold: int) -> str:
    pair = f"{away}{home}"
    event = f"{series}-{stamp}{pair}".lower()
    ticker = f"{series.upper()}-{stamp}{pair}-{team}{code}-{threshold}"
    return (
        f"https://kalshi.com/markets/{series}/{slug}/{event}"
        f"?marketTicker={ticker}&orderSide=yes"
    )


def game_buy_url(sport: str, stamp: str, away: str, home: str, pick: str) -> str:
    series = "kxnflgame" if sport == "NFL" else "kxnbagame"
    slug = "nfl-game" if sport == "NFL" else "nba-game"
    pair = f"{away}{home}"
    event = f"{series}-{stamp}{pair}".lower()
    ticker = f"{series.upper()}-{stamp}{pair}-{pick}"
    return (
        f"https://kalshi.com/markets/{series}/{slug}/{event}"
        f"?marketTicker={ticker}&orderSide=yes"
    )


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
                rows.append({
                    "kind": "prop",
                    "sport": sport,
                    "bucket": nfl_bucket(g["start_time"]) if sport == "NFL" else "NBA",
                    "player": name,
                    "team": p["team"],
                    "kalshi_team": team,
                    "stat": stat,
                    "threshold": thr,
                    "side": "Yes",
                    "label": f"{name} {thr}+ {stat}",
                    "game": f"{g['away']}@{g['home']}",
                    "start": g["start_time"],
                    "mean": round(mean, 2),
                    "p": round(p_hit, 4),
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
        rows.append({
            "kind": "ml",
            "sport": sport,
            "bucket": nfl_bucket(g["start_time"]) if sport == "NFL" else "NBA",
            "player": team,
            "team": team,
            "kalshi_team": pick,
            "stat": "winner",
            "threshold": None,
            "side": "Yes",
            "label": f"{team} to win",
            "game": f"{g['away']}@{g['home']}",
            "start": g["start_time"],
            "mean": None,
            "p": round(p, 4),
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


def _diversify(rows: list[dict], n: int, *, max_per_player: int = 1, max_per_game: int = 2,
               sort_key=None) -> list[dict]:
    keyfn = sort_key or (lambda x: -x["p"])
    out, seen_p, seen_g = [], {}, {}
    for r in sorted(rows, key=keyfn):
        pk = (r.get("player") or "").lower()
        if seen_p.get(pk, 0) >= max_per_player:
            continue
        if seen_g.get(r["game"], 0) >= max_per_game:
            continue
        out.append(r)
        seen_p[pk] = seen_p.get(pk, 0) + 1
        seen_g[r["game"]] = seen_g.get(r["game"], 0) + 1
        if len(out) >= n:
            break
    return out


def _card(title: str, sub: str, legs: list[dict]) -> dict:
    return {
        "title": title,
        "sub": sub,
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
                "url": r["url"],
            }
            for r in legs
        ],
    }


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

    # reuse async builder pieces without jersey refetch
    cards: list[dict] = []
    for sport in ("NBA", "NFL"):
        S = (board.get("sports") or {}).get(sport) or {}
        games = S.get("games") or []
        players = S.get("players") or []
        props = _candidate_rows(sport, games, players, jerseys)
        winners = _winner_rows(sport, games)
        # Safer = hardest milestone still ≥ ~70% model hit chance, then rank by p.
        # Price = hardest milestone in the ~48–68% band.
        if sport == "NBA":
            safe = _best_milestone_per_player(props, min_p=0.70, max_p=0.93)
            odds = _best_milestone_per_player(props, min_p=0.48, max_p=0.68)
            cards.append(_card(
                "NBA props · highest hit chance",
                "Hardest Kalshi milestone still ≥70% on the model · click Add for YES",
                _diversify(safe, 6, sort_key=lambda x: (-x["p"], -(x.get("threshold") or 0))),
            ))
            cards.append(_card(
                "NBA props · better price",
                "Hardest milestone in the 48–68% band",
                _diversify(odds, 6, sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
            ))
            cards.append(_card(
                "NBA winners · backup",
                "Game winners if you want ML legs",
                _diversify(winners, 6, max_per_game=1),
            ))
        else:
            for bucket, title, n in (
                ("TNF", "TNF props · highest hit chance", 4),
                ("SUN", "Sunday props · highest hit chance", 6),
                ("MNF", "MNF props · highest hit chance", 4),
            ):
                pool = _best_milestone_per_player(
                    [r for r in props if r["bucket"] == bucket], min_p=0.68, max_p=0.93
                )
                legs = _diversify(
                    pool, n,
                    max_per_game=3 if bucket != "SUN" else 2,
                    sort_key=lambda x: (-x["p"], -(x.get("threshold") or 0)),
                )
                if not legs:
                    legs = _diversify([r for r in winners if r["bucket"] == bucket], n, max_per_game=1)
                cards.append(_card(title, f"{bucket} · hardest high-probability Kalshi YES", legs))
            sun_odds = _best_milestone_per_player(
                [r for r in props if r["bucket"] == "SUN"], min_p=0.48, max_p=0.68
            )
            cards.append(_card(
                "Sunday props · better price",
                "Closer milestones",
                _diversify(sun_odds, 6, sort_key=lambda x: (-(x.get("threshold") or 0), -x["p"])),
            ))

    return {
        "generated_at": board.get("generated_at"),
        "note": "Highest-probability Kalshi milestone props from DK projections. Click Add to open YES on Kalshi; confirm there.",
        "cards": cards,
        "jersey_count": len(jerseys),
    }

"""Upset-risk flags and news headlines for each game card.

Flags come from the injury table the board already uses (who is out / doubtful / questionable, by position group);
headlines come from ESPN's per-team news feed, filtered to the kinds of stories that move a game: injuries, practice
reports, suspensions, benchings, quarterback changes and locker-room trouble. Nothing here changes any projection.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

# IR/PUP are long-term and already in the lines and recent form; only this-week designations count as news
OUT = ("Out", "Suspended")
DOUBT = ("Doubtful",)
QUEST = ("Questionable", "Day-To-Day")

# ESPN position codes -> the unit a loss hurts
UNITS = {
    "OL": ("OT", "T", "G", "C", "OG", "OL", "LT", "RT"),
    "pass rush": ("DE", "DT", "EDGE", "OLB", "NT", "DL"),
    "linebackers": ("LB", "ILB", "MLB"),
    "secondary": ("CB", "S", "FS", "SS", "DB"),
    "receivers": ("WR", "TE"),
    "backfield": ("RB", "FB"),
}
NEWS_WORDS = re.compile(
    r"injur|ruled out|out for|out vs|questionable|doubtful|practice|did not practice|dnp|limited|suspen|benched|"
    r"starting quarterback|to start|will start|replace|concussion|protocol|surgery|torn|acl|achilles|ankle|knee|hamstring|"
    r"locker room|feud|fined|released|waived|traded|illness|arrest|discipline|inactive|return", re.I)
NEWS_DAYS = 4


def _unit(pos: str | None) -> str | None:
    p = (pos or "").upper()
    if p == "QB":
        return "QB"
    for u, codes in UNITS.items():
        if p in codes:
            return u
    return None


def team_flags(sport: str, rows: list[dict], starter_id: int | None = None) -> list[dict]:
    """rows: injury rows of ONE team ({player, status, pos}). Returns [{level, text}] with level high|med|low.
    starter_id: the team's starting QB (most recent pass attempts); backups on the report are ignored."""
    out = [r for r in rows if r["status"] in OUT]
    doubt = [r for r in rows if r["status"] in DOUBT]
    quest = [r for r in rows if r["status"] in QUEST]
    flags: list[dict] = []
    if sport == "NFL":
        for r in out + doubt + quest:
            if _unit(r.get("pos")) == "QB" and (starter_id is None or r.get("player_id") == starter_id):
                lvl = "high" if r["status"] in OUT + DOUBT else "med"
                word = "OUT" if r["status"] in OUT else r["status"].upper()
                flags.append({"level": lvl, "text": f"QB {r['player']} {word}" + (" - backup starts" if lvl == "high" else " - watch practice reports")})
        for unit in UNITS:
            names = [r["player"] for r in out + doubt if _unit(r.get("pos")) == unit]
            need = 3
            if len(names) >= need:
                flags.append({"level": "high" if len(names) >= 5 else "med",
                              "text": f"{unit}: {len(names)} out/doubtful ({', '.join(names[:3])}{'…' if len(names) > 3 else ''})"})
    else:
        names = [r["player"] for r in out + doubt]
        if len(names) >= 2:
            flags.append({"level": "high" if len(names) >= 4 else "med",
                          "text": f"{len(names)} out/doubtful ({', '.join(names[:3])}{'…' if len(names) > 3 else ''})"})
    if len(quest) >= 4:
        flags.append({"level": "low", "text": f"{len(quest)} questionable"})
    return flags


def game_risk(sport: str, game: dict, inj_by_team: dict[str, list[dict]], starters: dict[str, int] | None = None) -> dict:
    sides = []
    for t in (game["away"], game["home"]):
        fl = team_flags(sport, inj_by_team.get(t, []), (starters or {}).get(t))
        sides.append({"team": t, "flags": fl})
    rank = {"high": 2, "med": 1, "low": 0}
    top = max([rank[f["level"]] for s in sides for f in s["flags"]] or [-1])
    # an underdog that is healthier than a favourite is where upsets come from: flag the favourite when it is hurt more
    hurt = {s["team"]: sum(rank[f["level"]] + 1 for f in s["flags"]) for s in sides}
    spread = (game.get("lines") or {}).get("spread")
    fav = None
    if spread is not None and spread != 0:
        fav = game["home"] if spread < 0 else game["away"]
    other = game["away"] if fav == game["home"] else game["home"]
    upset = bool(fav and hurt.get(fav, 0) >= hurt.get(other, 0) + 3)
    return {"sides": sides, "level": ["low", "med", "high"][top] if top >= 0 else None, "upset_watch": upset, "fav": fav}


def pick_news(items: list[dict], team: str, now: datetime | None = None, limit: int = 3) -> list[dict]:
    """items: ESPN news articles. Keeps recent, relevant headlines, newest first."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=NEWS_DAYS)
    seen, out = set(), []
    for a in items or []:
        title = (a.get("headline") or "").strip()
        if not title or title in seen or not NEWS_WORDS.search(title + " " + (a.get("description") or "")):
            continue
        try:
            d = datetime.fromisoformat(str(a.get("published", "")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if d < cutoff:
            continue
        seen.add(title)
        link = ((a.get("links") or {}).get("web") or {}).get("href")
        out.append({"team": team, "h": title[:160], "d": d.isoformat(), "u": link})
    out.sort(key=lambda x: x["d"], reverse=True)
    return out[:limit]

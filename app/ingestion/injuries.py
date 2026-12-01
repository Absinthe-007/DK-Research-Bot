"""
Injury reports from ESPN's public injuries JSON (keyed by ESPN athlete id, so no name
matching), with a BeautifulSoup fallback on the ESPN injuries HTML page.

Statuses normalized to: Out | Doubtful | Questionable | Probable | Day-To-Day | IR | PUP | Suspended
"""
from __future__ import annotations

import logging
import re

from bs4 import BeautifulSoup

from sqlalchemy import text

from app.db.base import session_scope
from app.db.models import InjuryReport
from app.db.reference import ESPN_PATH
from app.ingestion.common import player_ids_by_espn, player_index, resolve_player, tracked, ts
from app.ingestion.http import http

log = logging.getLogger(__name__)
HTML = {"NFL": "https://www.espn.com/nfl/injuries", "NBA": "https://www.espn.com/nba/injuries"}
_ID = re.compile(r"/id/(\d+)")
_STATUS = {
    "out": "Out", "doubtful": "Doubtful", "questionable": "Questionable", "probable": "Probable",
    "day-to-day": "Day-To-Day", "injured reserve": "IR", "ir": "IR", "physically unable to perform": "PUP",
    "pup": "PUP", "suspension": "Suspended", "suspended": "Suspended",
}


def normalize_status(s: str | None) -> str:
    return _STATUS.get((s or "").strip().lower(), (s or "Unknown").strip().title())


async def _from_api(sport: str) -> list[dict]:
    body, _ = await http().get(f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sport]}/injuries", cache_ttl=300)
    out = []
    for team in body.get("injuries", []):
        for inj in team.get("injuries", []):
            ath = inj.get("athlete") or {}
            links = " ".join(l.get("href", "") for l in ath.get("links", []))
            m = _ID.search(links)
            det = inj.get("details") or {}
            out.append(dict(
                espn_id=m.group(1) if m else None, name=ath.get("displayName"),
                team=(ath.get("team") or {}).get("abbreviation"),
                status=normalize_status(inj.get("status")),
                injury=" ".join(x for x in (det.get("side"), det.get("type"), det.get("detail")) if x and x != "Not Specified") or None,
                comment=inj.get("shortComment"), return_date=det.get("returnDate"), reported_at=ts(inj.get("date")),
            ))
    return [o for o in out if o["name"]]


# Statuses that take a player off the field. Roster entries with these are trusted over silence in the injuries feed.
UNAVAILABLE = ("Out", "IR", "PUP", "Suspended", "Doubtful")


def parse_roster_injuries(body: dict, team_abbr: str | None) -> list[dict]:
    """Injury entries embedded in an ESPN team roster (`athlete.injuries[].status`).

    ESPN's league-wide injuries feed drops long-term injured-reserve players (and so anyone sidelined for weeks),
    but the roster still carries them, e.g. Puka Nacua: roster says "Injured Reserve", injuries feed says nothing.
    Only unavailable statuses are returned; "Questionable"-type notes already come through the main feed."""
    out = []
    for grp in body.get("athletes", []):
        for a in (grp.get("items") if isinstance(grp, dict) and "items" in grp else [grp]):
            if not isinstance(a, dict):
                continue
            for inj in a.get("injuries") or []:
                status = normalize_status(inj.get("status"))
                if status not in UNAVAILABLE:
                    continue
                out.append(dict(espn_id=str(a.get("id")) if a.get("id") is not None else None,
                                name=a.get("displayName") or a.get("fullName"), team=team_abbr, status=status,
                                injury=None, comment=None, return_date=None, reported_at=ts(inj.get("date"))))
                break
    return [o for o in out if o["name"]]


async def _from_rosters(sport: str, teams: list[tuple[str, str]]) -> list[dict]:
    """(espn_id, abbr) pairs -> unavailable players found on those rosters. A failed team is skipped, never fatal."""
    out: list[dict] = []
    for espn_id, abbr in teams:
        try:
            body, _ = await http().get(
                f"https://site.api.espn.com/apis/site/v2/sports/{ESPN_PATH[sport]}/teams/{espn_id}/roster", cache_ttl=900)
        except Exception as e:
            log.warning("roster injuries %s failed: %s", abbr, e)
            continue
        out += parse_roster_injuries(body, abbr)
    return out


def merge_injuries(primary: list[dict], extra: list[dict]) -> list[dict]:
    """Primary feed wins; roster-only players are appended. Matched on ESPN id, then on lower-cased name."""
    have_id = {i["espn_id"] for i in primary if i.get("espn_id")}
    have_name = {(i["name"] or "").strip().lower() for i in primary}
    return primary + [e for e in extra if e.get("espn_id") not in have_id and (e["name"] or "").strip().lower() not in have_name]


async def _active_teams(s, sport: str) -> list[tuple[str, str]]:
    """Teams with a game in the next 8 days (keeps the extra requests to ~2 per game). Falls back to every team."""
    rows = (await s.execute(text("""
        SELECT DISTINCT t.espn_id, t.abbr FROM games g JOIN teams t ON t.id IN (g.home_team_id, g.away_team_id)
        WHERE g.sport = :sp AND NOT g.completed AND g.start_time > now() - interval '4 hours'
          AND g.start_time < now() + interval '8 days'"""), {"sp": sport})).all()
    if not rows:
        rows = (await s.execute(text("SELECT espn_id, abbr FROM teams WHERE sport = :sp"), {"sp": sport})).all()
    return [(r[0], r[1]) for r in rows]


async def _from_html(sport: str) -> list[dict]:
    html, _ = await http().get(HTML[sport], as_text=True, cache_ttl=300)
    soup = BeautifulSoup(html, "lxml")
    out = []
    for table in soup.find_all("table"):
        headers = [th.get_text(strip=True).upper() for th in table.find_all("th")]
        if "NAME" not in headers or "STATUS" not in headers:
            continue
        ix = {h: i for i, h in enumerate(headers)}
        for tr in (table.find("tbody") or table).find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < len(headers):
                continue
            a = tds[ix["NAME"]].find("a", href=True)
            m = _ID.search(a["href"]) if a else None
            out.append(dict(espn_id=m.group(1) if m else None, name=tds[ix["NAME"]].get_text(" ", strip=True), team=None,
                            status=normalize_status(tds[ix["STATUS"]].get_text(strip=True)), injury=None,
                            comment=tds[ix["COMMENT"]].get_text(" ", strip=True) if "COMMENT" in ix else None,
                            return_date=None, reported_at=None))
    return out


@tracked("injuries")
async def sync_injuries(sport: str) -> int:
    source = "espn_api"
    try:
        items = await _from_api(sport)
    except Exception as e:
        log.warning("ESPN injury API failed (%s); falling back to HTML", e)
        items, source = await _from_html(sport), "espn_html"
    try:
        async with session_scope() as s:
            teams = await _active_teams(s, sport)
        extra = await _from_rosters(sport, teams)
        merged = merge_injuries(items, extra)
        if len(merged) > len(items):
            log.info("%s: %d unavailable players found only on rosters (not in the injuries feed)", sport, len(merged) - len(items))
        items = merged
    except Exception as e:                       # the roster pass is a bonus: never block the main feed
        log.warning("roster injury supplement skipped: %s", e)
    async with session_scope() as s:
        by_id = await player_ids_by_espn(s, sport)
        by_name = await player_index(s, sport)
        s.add_all([InjuryReport(sport=sport, player_id=by_id.get(i["espn_id"]) or resolve_player(i["name"], by_name),
                                player_name_raw=i["name"], team_abbr=i["team"], status=i["status"], injury=i["injury"],
                                comment=i["comment"], return_date=i["return_date"], reported_at=i["reported_at"],
                                source=source) for i in items])
    return len(items)

"""
+EV scanner: latest DraftKings prop prices x model projections -> edges, Kelly sizing,
and the `picks` ledger (flagged edges frozen at their last pre-game state for grading).
"""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import delete, text

from app.config import get_settings
from app.db.base import session_scope
from app.db.models import Edge
from app.db.models import Projection as ProjRow
from app.engine.calibration import apply_shrink
from app.engine.shrink_fit import current_calibrator, current_shrink
from app.engine.distributions import market_implied_mean, prob_over_under, refit_at_mean
from app.engine.ev import screen
from app.engine.kelly import BetCandidate, allocate
from app.engine import odds_math
from app.engine.projector import MODEL_VERSION, project
from app.engine.statboard import NBA_STATS, NFL_STATS
from app.engine.weight_fit import fitted_weights, weight_for
from app.engine.clv_gate import market_gates, may_flag
from app.engine import market_veto as MV
from app.ingestion.common import tracked

# Questionable / Doubtful play-probability floors for auto-flagging.
DNP_SOFT_SUPPRESS = 0.85   # below this, require 1.5x the usual edge bar
DNP_HARD_SUPPRESS = 0.35   # Doubtful and worse: project, never auto-flag

log = logging.getLogger(__name__)

# Use Shin vig removal if available (commit a3e69b9), fallback to power method
_devig = getattr(odds_math, "devig_shin", odds_math.devig_power)

CURRENT_PROPS_SQL = """
SELECT * FROM current_props
WHERE sport=:sport AND start_time > now()
ORDER BY game_id, player_id, market_key, kind, line
"""


# NBA's projector already shifts usage for the single biggest absence (with/without splits), so only half of the
# adjustment layer's factor (square root) is applied there to avoid double counting. NFL's projector has no such shift.
USAGE_FACTOR_POWER = {"NBA": 0.5, "NFL": 1.0}
USAGE_MIN_CHANGE = 0.01


async def _usage_factors(s, sport: str) -> dict[tuple, float]:
    """(game_id, player_id, market_key) -> multiplier from the injury/inactives adjustment layer (empty if it is off
    or has not run). Only markets that map to an adjusted stat appear."""
    from app.engine.adjust import adjusted_enabled
    if not adjusted_enabled():
        return {}
    stat_to_market = {k: v[2] for k, v in (NBA_STATS if sport == "NBA" else NFL_STATS).items() if v[2]}
    try:
        rows = (await s.execute(text(
            "SELECT game_id, player_id, stat, factor FROM adjusted_stat_projections WHERE sport=:sp"), {"sp": sport})).all()
    except Exception as e:                          # table missing on a very old database: just skip
        log.warning("usage factors skipped: %s", e)
        return {}
    pw = USAGE_FACTOR_POWER.get(sport, 1.0)
    return {(g, p, stat_to_market[st]): float(f) ** pw for g, p, st, f in rows
            if st in stat_to_market and f is not None and f > 0}


def apply_usage_factor(proj, factor: float | None) -> bool:
    """Scale a projection's mean by the usage factor, keeping its distribution shape. Returns True if applied."""
    if not factor or abs(factor - 1.0) < USAGE_MIN_CHANGE or proj.mean <= 0:
        return False
    before = proj.mean
    proj.dist = refit_at_mean(proj.dist, before * factor)
    proj.mean, proj.std = proj.dist.mean, proj.dist.std
    proj.inputs.update(usage_factor=round(factor, 4), mean_before_usage=before)
    proj.flags.append(f"USAGE {'UP' if factor > 1 else 'DOWN'} x{factor:.2f}: teammates out ({before:.1f} -> {proj.mean:.1f})")
    return True


def jsonable(d):
    from decimal import Decimal
    import numpy as np
    if isinstance(d, Decimal):
        return float(d)
    if isinstance(d, dict):
        return {k: jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple, set)):
        return [jsonable(v) for v in d]
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    if isinstance(d, np.ndarray):
        return d.tolist()
    if hasattr(d, "isoformat"):
        return d.isoformat()
    return d


def _fair_two_way(over_row: dict, under_row: dict) -> list[float]:
    """De-vig a two-way Over/Under pair. If either price was estimated (-115 placeholder),
    assume a symmetric 50/50 split on the line rather than trusting a mix of real + placeholder juice."""
    if over_row.get("price_estimated") or under_row.get("price_estimated"):
        return [0.5, 0.5]
    return _devig([over_row["price"], under_row["price"]])


@tracked("ev_scan")
async def scan(sport: str) -> int:
    st = get_settings()
    async with session_scope() as s:
        props = (await s.execute(text(CURRENT_PROPS_SQL), {"sport": sport})).mappings().all()

        markets: dict[tuple, dict] = defaultdict(dict)
        for p in props:
            markets[(p["game_id"], p["player_id"], p["market_key"], p["kind"], p["line"])][p["side"]] = p

        by_player: dict[tuple, list] = defaultdict(list)
        for (gid, pid, mkey, kind, line), sides in markets.items():
            by_player[(gid, pid, mkey)].append((kind, line, sides))

        # ---- pass 1: model projection + market-implied mean for every player/market
        usage = await _usage_factors(s, sport)
        proj_cache: dict[tuple, object] = {}
        anchors: dict[tuple, tuple] = {}
        for ck, entries in by_player.items():
            try:
                proj = await project(s, *ck)
            except Exception as e:
                log.debug("skip %s: %s", ck, e)
                proj_cache[ck] = None
                continue
            apply_usage_factor(proj, usage.get(ck))      # teammates out -> more minutes / targets / carries
            proj_cache[ck] = proj
            # main two-way line = the pair priced closest to 50/50 (estimated prices count: the LINE is still DK's)
            pairs = [(line, sides) for kind, line, sides in entries if kind == "ou" and "Over" in sides and "Under" in sides]
            if pairs:
                line0, sides0 = min(
                    pairs,
                    key=lambda x: abs(_fair_two_way(x[1]["Over"], x[1]["Under"])[0] - 0.5),
                )
                fair_over_cond = _fair_two_way(sides0["Over"], sides0["Under"])[0]
                # Account for push probability on integer lines (e.g. 20.0 pts) so conditional
                # non-push probability isn't mistaken for unconditional P(X > line0)
                _, _, push0 = prob_over_under(proj.dist, line0)
                fair_over_uncond = fair_over_cond * (1.0 - push0)
                m_mkt = market_implied_mean(proj.dist, line0, fair_over_uncond)
                if m_mkt is not None:
                    anchors[ck] = (m_mkt, line0)

        # ---- slate calibration: remove the model's SYSTEMATIC bias per market (e.g. a stale
        # early-season baseline that runs 4% low for everyone) so only player-specific
        # disagreement with the market survives. Median of market/model means, n >= 8.
        ratios: dict[str, list] = defaultdict(list)
        for ck, (m_mkt, _l) in anchors.items():
            if proj_cache[ck].mean > 0:
                ratios[ck[2]].append(m_mkt / proj_cache[ck].mean)
        calib = {m: float(np.clip(np.median(r), 0.8, 1.25)) for m, r in ratios.items() if len(r) >= 8}
        pooled = [x for r in ratios.values() for x in r]
        if len(pooled) >= 8:          # small slates (one MNF game): pool all markets for this sport
            for m in ratios:
                calib.setdefault(m, float(np.clip(np.median(pooled), 0.8, 1.25)))

        # ---- pass 2: blend, evaluate every line
        # Fit honesty shrink + ProbCalibrator once per scan from the graded ledger.
        # Auto-fit per-market model weights from recent graded residuals (falls back to static table).
        shrink = await current_shrink(s)
        calibrator = await current_calibrator(s)
        mkt_weights = await fitted_weights(s)
        gates = await market_gates(s)
        # Prediction-market fair probs keyed by market (lazy per market_key)
        pm_cache: dict[str, dict] = {}
        log.info("%s scan using shrink=%.2f calibrator_fitted=%s fitted_weights=%d clv_gates=%d",
                 sport, shrink, calibrator.fitted, len(mkt_weights), len(gates))

        results = []
        for ck, entries in by_player.items():
            proj = proj_cache.get(ck)
            if proj is None:
                continue
            anchored = None
            if ck in anchors:
                m_mkt, line0 = anchors[ck]
                c = calib.get(ck[2], 1.0)
                w = weight_for(ck[2], mkt_weights, st.model_weight)
                blended = w * proj.mean * c + (1 - w) * m_mkt
                anchored = refit_at_mean(proj.dist, blended)
                proj.inputs.update(
                    model_mean=proj.mean, slate_calibration=c, market_mean=m_mkt,
                    blended_mean=blended, model_weight=w, anchor_line=line0,
                )
                gap = abs(proj.mean * c - m_mkt) / max(m_mkt, 0.5)
                if gap > st.max_model_market_gap:
                    # A 30%+ disagreement is almost always news/role the box scores can't see
                    # (minutes cap, new team, starter returning) - show it, never auto-flag it.
                    proj.flags.append(
                        f"MODEL FAR FROM MARKET ({proj.mean * c:.1f} vs {m_mkt:.1f}) - likely role/news change"
                    )
                    proj.inputs["suppressed"] = True
            else:
                proj.flags.append("NO TWO-WAY MARKET TO ANCHOR - informational only")

            if anchored is not None:     # store the distribution actually used before scoring lines
                proj.dist, proj.mean, proj.std = anchored, anchored.mean, anchored.std

            thr = st.edge_threshold_for(ck[2])
            p_active = float(proj.inputs.get("p_active", 1.0) or 1.0)
            for kind, line, sides in entries:
                # Use empirical-blended probabilities for standard O/U lines, pure parametric for alt ladders.
                # Projection.probs already applies the DNP (p_active) mixture for O/U.
                if kind == "ou":
                    pr = proj.probs(line, blend=True)
                    over_p, under_p, push = pr["over"], pr["under"], pr["push"]
                    void = float(pr.get("void", 0.0) or 0.0)
                else:
                    over_p, under_p, push = prob_over_under(proj.dist, line)
                    # Alts also void on DNP; scale the actioned mass the same way.
                    void = max(0.0, 1.0 - p_active)
                    if void > 0:
                        over_p, under_p, push = over_p * p_active, under_p * p_active, push * p_active

                over, under = sides.get("Over"), sides.get("Under")
                if over and under and not (over.get("price_estimated") or under.get("price_estimated")):
                    fair_cond = _devig([over["price"], under["price"]])
                    # Unconditional fair win mass: conditional non-push share × actioned (non-void) mass.
                    # With the DNP mixture, push is already push_cond·p_active, so (1 - push - void)
                    # equals p_active·(1 - push_cond).
                    actioned_non_push = max(0.0, 1.0 - push - void)
                    fair = [fair_cond[0] * actioned_non_push, fair_cond[1] * actioned_non_push]
                else:
                    fair = [None, None]

                line_thr = thr
                if p_active < DNP_SOFT_SUPPRESS:
                    line_thr = thr * 1.5

                for row, p_win_raw, f in ((over, over_p, fair[0]), (under, under_p, fair[1])):
                    if row is None:
                        continue
                    is_est = bool(row.get("price_estimated"))
                    flags = list(proj.flags)
                    if is_est:
                        flags.append("DK PRICE NOT PUBLISHED - assumed -115, check the app")
                    if void >= 0.05:
                        flags.append(f"DNP RISK {void:.0%} (play-prob {p_active:.0%})")
                    # Calibrate stated win chance toward graded hit rates before edge / flagging.
                    p_win = float(calibrator.predict(p_win_raw))
                    if abs(p_win - p_win_raw) >= 0.005:
                        flags.append(f"CALIBRATED {p_win_raw:.3f} -> {p_win:.3f}")
                    res = screen(row["side"], line, row["price"], p_win, push, f, line_thr, flags, void_prob=void)
                    if kind == "alt":
                        # one-sided ladders carry a bigger, unknowable hold -> stricter bar + price band
                        res.flagged = (
                            res.edge >= st.alt_edge_threshold
                            and st.alt_min_price <= row["price"] <= st.alt_max_price
                        )
                    if ck[2] in st.no_flag_markets or not may_flag(ck[2], gates, set(st.no_flag_markets)):
                        res.flagged = False   # projected and shown, but not a play (poor graded record / CLV gate)
                        if ck[2] in gates and not gates[ck[2]].allow:
                            res.flags = res.flags + [f"CLV GATE: {gates[ck[2]].reason}"]
                    if anchored is None or proj.inputs.get("suppressed") or is_est:
                        res.flagged = False   # no market anchor / implausible gap / fake price: informational only
                    if p_active < DNP_HARD_SUPPRESS:
                        res.flagged = False
                        res.flags = res.flags + ["DNP HARD SUPPRESS - doubtful/out play-prob too low"]
                    # Prediction-market veto when Kalshi/Polymarket fair fights our side hard.
                    if res.flagged:
                        if ck[2] not in pm_cache:
                            pm_cache[ck[2]] = await MV.load_pm_overs(s, sport, ck[2])
                        hit = MV.match_player_fair(
                            pm_cache[ck[2]], proj.inputs.get("player_name"), float(line),
                        )
                        if hit:
                            veto = MV.decide(row["side"], p_win, hit[0], source=hit[1])
                            if veto.blocked:
                                res.flagged = False
                                res.flags = res.flags + [veto.reason or "PM VETO"]
                    # Honesty gate: after shrink toward fair, claimed edge must still clear min_honest_edge.
                    if res.flagged:
                        ref = (res.fair_prob if res.fair_prob is not None
                               else res.model_prob - res.edge)
                        honest_p = apply_shrink(res.model_prob, ref, shrink)
                        honest_edge = honest_p - ref
                        if honest_edge < st.min_honest_edge:
                            res.flagged = False
                            res.flags = res.flags + [
                                f"HONEST EDGE TOO SMALL ({honest_edge:.3f} < {st.min_honest_edge:.3f})"
                            ]
                    results.append((proj, row, kind, res))

        # ---- persist projections + edges (latest scan only)
        await s.execute(delete(Edge).where(Edge.sport == sport))
        await s.execute(
            text("""DELETE FROM projections p USING games g
                    WHERE p.game_id=g.id AND g.sport=:sp AND g.start_time > now()"""),
            {"sp": sport},
        )
        proj_rows: list[tuple[tuple, ProjRow]] = []
        for proj in filter(None, proj_cache.values()):
            row = ProjRow(
                game_id=proj.game_id, player_id=proj.player_id, market_key=proj.market_key,
                model_version=MODEL_VERSION, mean=proj.mean, std=proj.std,
                dist_family=proj.dist.family, dist_params=jsonable(proj.dist.params),
                sample_size=proj.sample_size,
                inputs=jsonable({**proj.inputs, "flags": proj.flags, "recent": proj.history[-10:]}),
            )
            s.add(row)
            proj_rows.append(((proj.game_id, proj.player_id, proj.market_key), row))
        await s.flush()
        proj_ids: dict[tuple, int] = {k: r.id for k, r in proj_rows}

        # One play per player+market: a ladder of correlated alt lines is ONE opinion, not five bets.
        best: dict[tuple, tuple] = {}
        for item in results:
            p, _row, _k, r = item
            key = (p.game_id, p.player_id, p.market_key)
            if r.flagged and (key not in best or r.ev_per_unit > best[key][3].ev_per_unit):
                best[key] = item
        keep = {id(v) for v in best.values()}
        for item in results:
            if item[3].flagged and id(item) not in keep:
                item[3].flagged = False
                item[3].flags = item[3].flags + ["SUPERSEDED by a better line for this player/market"]

        flagged = [r for r in results if r[3].flagged]
        # Size stakes on the HONEST chance (claimed gap shrunk toward the fair price by what graded picks have
        # delivered). Bets whose honest EV is <= 0 get no stake.
        log.info("%s Kelly sizing on shrunk probabilities (shrink %.2f, %d flagged)", sport, shrink, len(flagged))
        sizing = allocate(
            [BetCandidate(str(i), p.game_id,
                          apply_shrink(r.model_prob, r.model_prob - r.edge, shrink), r.price, r.push_prob)
             for i, (p, _row, _k, r) in enumerate(flagged)],
            st.bankroll, st.kelly_fraction, st.max_stake_pct, st.max_total_exposure_pct,
        )
        flagged_ids = {id(x): str(i) for i, x in enumerate(flagged)}

        for item in results:
            p, row, kind, r = item
            k = sizing.get(flagged_ids.get(id(item), ""), {"kelly_full": 0.0, "stake_pct": 0.0})
            s.add(Edge(projection_id=proj_ids[(p.game_id, p.player_id, p.market_key)], prop_snapshot_id=row["id"],
                       sport=sport, kind=kind, side=r.side, line=r.line, price=r.price, model_prob=r.model_prob,
                       push_prob=r.push_prob, breakeven_prob=r.breakeven_prob, fair_prob=r.fair_prob, edge=r.edge,
                       ev_per_unit=r.ev_per_unit, kelly_full=k["kelly_full"], stake_pct=k["stake_pct"],
                       flagged=r.flagged, flags=r.flags))

        # ---- picks ledger
        now = datetime.now(timezone.utc)
        scanned_games = list({k[0] for k in markets})
        if scanned_games:
            await s.execute(text("""UPDATE picks SET active=false WHERE game_id = ANY(:g) AND result IS NULL"""),
                            {"g": scanned_games})
        for i, (p, row, kind, r) in enumerate(flagged):
            await s.execute(text("""
                INSERT INTO picks (sport, game_id, player_id, market_key, kind, side, line, price, first_price,
                                   model_prob, edge, stake_pct, proj_mean, usage_factor, active, first_flagged_at, last_seen_at)
                VALUES (:sp,:g,:p,:m,:k,:sd,:l,:pr,:pr,:mp,:e,:st,:pm,:uf,true,:now,:now)
                ON CONFLICT (game_id, player_id, market_key, kind, side, line) DO UPDATE SET
                  price=EXCLUDED.price, model_prob=EXCLUDED.model_prob, edge=EXCLUDED.edge, stake_pct=EXCLUDED.stake_pct,
                  proj_mean=EXCLUDED.proj_mean, usage_factor=EXCLUDED.usage_factor, active=true,
                  last_seen_at=EXCLUDED.last_seen_at"""),
                dict(sp=sport, g=p.game_id, p=p.player_id, m=p.market_key, k=kind, sd=r.side, l=r.line, pr=r.price,
                     mp=r.model_prob, e=r.edge, st=sizing[str(i)]["stake_pct"], pm=p.mean, uf=p.inputs.get("usage_factor"), now=now))
        log.info("%s scan: %d markets, %d flagged", sport, len(markets), len(flagged))
        return len(flagged)

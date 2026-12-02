"""Central configuration, loaded from environment / .env (GitHub Actions sets these as env vars)."""
from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_WEIGHT_BY_MARKET: dict[str, float] = {
    # NBA high-liquidity scoring markets (lean heavily on DraftKings anchor)
    "player_points": 0.20,
    "player_points_rebounds_assists": 0.20,
    "player_points_rebounds": 0.20,
    "player_points_assists": 0.20,
    "player_rebounds_assists": 0.40,
    # NBA counting & peripheral markets (model rate x minutes adds strong signal)
    "player_assists": 0.45,
    "player_rebounds": 0.50,
    "player_threes": 0.45,
    "player_steals": 0.55,
    "player_blocks": 0.50,
    "player_steals_blocks": 0.50,
    "player_turnovers": 0.45,
    # NFL markets
    "player_pass_yds": 0.25,
    "player_rush_yds": 0.25,
    "player_reception_yds": 0.60,
    "player_receptions": 0.55,
    "player_pass_completions": 0.40,
    "player_pass_attempts": 0.25,
    "player_rush_attempts": 0.25,
    "player_pass_tds": 0.45,
    "player_pass_interceptions": 0.45,
    "player_rush_reception_yds": 0.30,
}

# Graded ledger (Dec 2026): these O/U markets burned units; still projected on the board, never auto-flagged.
NO_FLAG_MARKETS_DEFAULT: tuple[str, ...] = (
    "player_assists",
    "player_threes",
    "player_points_assists",
    "player_points_rebounds",
    "player_points_rebounds_assists",
    "player_rebounds_assists",
    "player_pass_attempts",
    "player_rush_attempts",
    "player_rush_yds",
)

# Markets where the graded record supports a lower edge bar (points + NFL receiving).
PREFERRED_MARKETS_DEFAULT: tuple[str, ...] = (
    "player_points",
    "player_reception_yds",
    "player_receptions",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://dkbot:dkbot@localhost:5432/dkbot"
    contact_email: str = "dk-research-bot@users.noreply.github.com"  # NWS asks for a contact in the UA

    # Optional The Odds API (https://the-odds-api.com). Unset = feature off, ESPN-only as before.
    odds_api_key: str = ""
    odds_api_max_credits_per_run: int = 40      # hard cap per pipeline refresh
    odds_api_min_remaining: int = 60            # stop calling once the account balance falls to this reserve
    odds_api_min_refetch_minutes: int = 120     # don't re-pull the same game's props more often than this

    # Default flag bar. Preferred markets use preferred_edge_threshold; alt lines use alt_edge_threshold.
    # Graded record: raw 8%+ edges were not +EV after juice; honesty-shrunk edge is the real gate.
    edge_threshold: float = 0.08
    preferred_edge_threshold: float = 0.05
    # After isotonic/Platt + honesty shrink, require at least this much edge vs fair to flag.
    min_honest_edge: float = 0.02

    # Final projection = MODEL_WEIGHT * model mean + (1 - MODEL_WEIGHT) * market-implied mean.
    # Sports-betting markets are sharp; an un-anchored box-score model disagrees with DK by
    # ~12 pts of probability on average (measured on a real slate), almost all of it noise.
    # Raise this only after the graded record shows the model adds information.
    model_weight: float = 0.35

    # One-sided "milestone" alt lines (e.g. 25+ points) are only flagged inside this price band:
    # deep tails are where any model's error is largest relative to the price.
    # Markets that are still projected (stat board) but never flagged as plays.
    no_flag_markets: tuple[str, ...] = NO_FLAG_MARKETS_DEFAULT
    preferred_markets: tuple[str, ...] = PREFERRED_MARKETS_DEFAULT

    max_model_market_gap: float = 0.30
    alt_edge_threshold: float = 0.10
    alt_min_price: int = -250
    alt_max_price: int = 250

    kelly_fraction: float = 0.25
    max_stake_pct: float = 0.02
    max_total_exposure_pct: float = 0.10
    bankroll: float = 1000.0

    # Fit isotonic/Platt on graded picks and apply before edge/Kelly. Off only for debugging.
    use_prob_calibrator: bool = True
    calibrator_method: str = "isotonic"
    calibrator_min_n: int = 80

    @field_validator("database_url", mode="before")
    @classmethod
    def _ensure_asyncpg(cls, v: str) -> str:
        if isinstance(v, str):
            if v.startswith("postgres://"):
                return "postgresql+asyncpg://" + v[len("postgres://") :]
            if v.startswith("postgresql://"):
                return "postgresql+asyncpg://" + v[len("postgresql://") :]
        return v

    def model_weight_for(self, market_key: str) -> float:
        """Per-market model weight. Backtested on ~8k graded NBA projections: the market alone
        is best for points/PRA (high-volume, heavily-bet), while counting stats gain from leaning on the model more."""
        w = MODEL_WEIGHT_BY_MARKET.get(market_key, self.model_weight)
        return float(min(1.0, max(0.0, w)))

    def edge_threshold_for(self, market_key: str) -> float:
        """Lower bar for markets that have graded +EV; default otherwise."""
        if market_key in self.preferred_markets:
            return float(self.preferred_edge_threshold)
        return float(self.edge_threshold)

    @property
    def user_agent(self) -> str:
        return f"dk-research-bot/2.4 (+{self.contact_email})"


@lru_cache
def get_settings() -> Settings:
    return Settings()

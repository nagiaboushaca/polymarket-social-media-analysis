"""
Polymarket data collector.

Pulls event metadata, market details, and historical price time-series
from the Gamma API and CLOB API.  No authentication required.

Usage:
    python -m src.polymarket              # collect all contracts in config
    python -m src.polymarket --slug fed-decision-in-october   # single contract
    python -m src.polymarket --list-events # list high-volume active events for discovery
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import pandas as pd

from src.config import (
    GAMMA_API_BASE,
    CLOB_API_BASE,
    DATA_API_BASE,
    DEFAULT_FIDELITY,
    CONTRACTS,
    WEATHER_SERIES,
    POLYMARKET_OUTPUT_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── HTTP helpers ───────────────────────────────────────────────────────────────

SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/json"})

MAX_RETRIES = 3
RETRY_BACKOFF = 2  # seconds, doubles each retry


def _get(url: str, params: dict | None = None) -> dict | list:
    """GET with retries and backoff."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = SESSION.get(url, params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                raise
            wait = RETRY_BACKOFF * (2 ** (attempt - 1))
            log.warning("Request failed (%s), retrying in %ds…", exc, wait)
            time.sleep(wait)


# ── Gamma API: event + market metadata ─────────────────────────────────────────

def fetch_event_by_slug(slug: str) -> dict:
    """Fetch an event (with nested markets) by its URL slug."""
    data = _get(f"{GAMMA_API_BASE}/events", params={"slug": slug})
    if not data:
        raise ValueError(f"No event found for slug '{slug}'")
    # API returns a list; take the first match
    return data[0] if isinstance(data, list) else data


def list_active_events(limit: int = 50, order: str = "volume_24hr") -> list[dict]:
    """List active events ordered by volume (for contract discovery)."""
    return _get(
        f"{GAMMA_API_BASE}/events",
        params={
            "active": "true",
            "closed": "false",
            "order": order,
            "ascending": "false",
            "limit": limit,
        },
    )


# ── CLOB API: historical prices ───────────────────────────────────────────────

def fetch_price_history(
    token_id: str,
    start_ts: int | None = None,
    end_ts: int | None = None,
    fidelity: int = DEFAULT_FIDELITY,
) -> list[dict]:
    """
    Fetch price history for a single CLOB token.

    Args:
        token_id: The clobTokenId (long numeric string).
        start_ts:  Unix timestamp for the start of the window.
                   Required by the API. Defaults to 2023-01-01 if None.
        end_ts:    Unix timestamp for the end of the window.
        fidelity:  Minutes per data point (60=hourly, 15=15-min).

    Returns:
        List of {"t": <unix_ts>, "p": <price>} dicts.
    """
    if start_ts is None:
        # Default to 2023-01-01 — API will return data from actual market start
        start_ts = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp())
    params = {"market": token_id, "fidelity": fidelity, "startTs": start_ts}
    if end_ts:
        params["endTs"] = end_ts
    data = _get(f"{CLOB_API_BASE}/prices-history", params=params)
    return data.get("history", [])


# ── Data API: trade-level data ─────────────────────────────────────────────────

def fetch_trades(
    market_id: str,
    limit: int = 1000,
    offset: int = 0,
) -> list[dict]:
    """
    Fetch individual trades for a market from the Data API.

    Args:
        market_id: The numeric market ID from Gamma API (e.g. "553810").
        limit: Max trades per page (API max is typically 1000).
        offset: Pagination offset.
    """
    return _get(
        f"{DATA_API_BASE}/trades",
        params={"market": market_id, "limit": limit, "offset": offset},
    )


def fetch_all_trades(market_id: str) -> list[dict]:
    """Paginate through all trades for a market."""
    all_trades = []
    offset = 0
    page_size = 1000
    while True:
        batch = fetch_trades(market_id, limit=page_size, offset=offset)
        if not batch:
            break
        all_trades.extend(batch)
        log.info("  fetched %d trades (total: %d)", len(batch), len(all_trades))
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(0.5)  # be polite
    return all_trades


# ── Gamma API: comments ────────────────────────────────────────────────────────

def fetch_comments(
    parent_entity_id: int | str,
    parent_entity_type: str = "Event",
    limit: int = 500,
    offset: int = 0,
) -> list[dict]:
    """
    Fetch a page of comments from the Gamma API.

    Args:
        parent_entity_id: The numeric event/series ID.
        parent_entity_type: One of "Event", "Series", "market".
        limit: Requested page size (API soft-caps at ~150-200).
        offset: Pagination offset.
    """
    return _get(
        f"{GAMMA_API_BASE}/comments",
        params={
            "parent_entity_type": parent_entity_type,
            "parent_entity_id": parent_entity_id,
            "limit": limit,
            "offset": offset,
            "order": "createdAt",
            "ascending": "true",
        },
    )


def fetch_all_comments(
    parent_entity_id: int | str,
    parent_entity_type: str = "Event",
) -> list[dict]:
    """
    Paginate through all comments for an event or series.

    Returns flat list of comment dicts with fields:
      id, body, parentEntityType, parentEntityID, userAddress,
      createdAt, updatedAt, profile, reactionCount, etc.
    """
    all_comments = []
    offset = 0
    page_size = 500  # request large, API will soft-cap
    while True:
        batch = fetch_comments(
            parent_entity_id, parent_entity_type, limit=page_size, offset=offset
        )
        if not batch:
            break
        all_comments.extend(batch)
        log.info("  fetched %d comments (total: %d)", len(batch), len(all_comments))
        if len(batch) < 100:  # API soft-caps around 150-200; stop if clearly done
            break
        offset += len(batch)
        time.sleep(0.5)  # rate-limit courtesy
    return all_comments


# ── Collect everything for one event ───────────────────────────────────────────

def collect_event(
    slug: str,
    fidelity: int = DEFAULT_FIDELITY,
    fetch_trades_flag: bool = False,
    fetch_comments_flag: bool = False,
    series_id: int | None = None,
) -> Path:
    """
    Full collection pipeline for a single event:
      1. Fetch event metadata + nested markets from Gamma API
      2. For each market, fetch price history from CLOB API
      3. Optionally fetch trade-level data from Data API
      4. Optionally fetch comments from Gamma API
      5. Save to output/polymarket/<slug>/

    Returns the output directory path.
    """
    log.info("═══ Collecting: %s ═══", slug)
    out = Path(POLYMARKET_OUTPUT_DIR) / slug
    out.mkdir(parents=True, exist_ok=True)

    # 1. Event metadata
    event = fetch_event_by_slug(slug)
    meta_path = out / "event_metadata.json"
    meta_path.write_text(json.dumps(event, indent=2))
    log.info("Saved event metadata → %s", meta_path)

    markets = event.get("markets", [])
    if not markets:
        log.warning("No markets found for event '%s'", slug)
        return out

    log.info("Found %d markets under this event", len(markets))

    # 2. Price history for each market's tokens
    for mkt in markets:
        mkt_id = mkt["id"]
        question = mkt.get("question", mkt.get("groupItemTitle", mkt_id))
        token_ids_raw = mkt.get("clobTokenIds", "[]")
        token_ids = json.loads(token_ids_raw) if isinstance(token_ids_raw, str) else token_ids_raw
        outcomes_raw = mkt.get("outcomes", "[]")
        outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else outcomes_raw

        log.info("Market %s: %s", mkt_id, question[:80])

        for i, token_id in enumerate(token_ids):
            outcome_label = outcomes[i] if i < len(outcomes) else f"outcome_{i}"
            log.info("  Fetching price history for '%s' token…", outcome_label)

            history = fetch_price_history(token_id, fidelity=fidelity)

            if not history:
                log.warning("  No price history returned for token %s", token_id[:20])
                continue

            # Convert to DataFrame and save
            df = pd.DataFrame(history)
            df.rename(columns={"t": "timestamp", "p": "price"}, inplace=True)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
            df["market_id"] = mkt_id
            df["token_id"] = token_id
            df["outcome"] = outcome_label

            safe_name = outcome_label.lower().replace(" ", "_").replace("+", "plus")
            fname = f"prices_mkt{mkt_id}_{safe_name}.parquet"
            fpath = out / fname
            df.to_parquet(fpath, index=False)
            log.info("  Saved %d price points → %s", len(df), fpath)

            time.sleep(0.3)  # rate-limit courtesy

        # 3. Optionally fetch trades
        if fetch_trades_flag:
            log.info("  Fetching trades for market %s…", mkt_id)
            trades = fetch_all_trades(mkt_id)
            if trades:
                tdf = pd.DataFrame(trades)
                tpath = out / f"trades_mkt{mkt_id}.parquet"
                tdf.to_parquet(tpath, index=False)
                log.info("  Saved %d trades → %s", len(tdf), tpath)

    # 4. Optionally fetch comments
    if fetch_comments_flag:
        event_id = event["id"]
        series_list = event.get("series", [])

        # Determine series ID: prefer explicit config override, then API response
        effective_series_id = series_id  # from config
        if not effective_series_id and series_list:
            effective_series_id = series_list[0]["id"]

        # Try Event-level comments first
        log.info("Fetching comments for event %s…", event_id)
        comments = fetch_all_comments(event_id, parent_entity_type="Event")

        # If empty and event belongs to a series, try Series-level comments
        if not comments and effective_series_id:
            log.info("  No event-level comments; trying Series %s…", effective_series_id)
            comments = fetch_all_comments(effective_series_id, parent_entity_type="Series")

        if comments:
            cdf = pd.DataFrame(comments)
            # Extract useful profile fields into top-level columns
            if "profile" in cdf.columns:
                cdf["user_name"] = cdf["profile"].apply(
                    lambda p: p.get("name", "") if isinstance(p, dict) else ""
                )
                cdf["user_pseudonym"] = cdf["profile"].apply(
                    lambda p: p.get("pseudonym", "") if isinstance(p, dict) else ""
                )
                cdf.drop(columns=["profile"], inplace=True)
            # Drop nested reactions column (save space; keep reactionCount)
            if "reactions" in cdf.columns:
                cdf.drop(columns=["reactions"], inplace=True)
            cpath = out / "comments.parquet"
            cdf.to_parquet(cpath, index=False)
            log.info("Saved %d comments → %s", len(cdf), cpath)
        else:
            log.warning("No comments found for event '%s'", slug)

    log.info("═══ Done: %s ═══\n", slug)
    return out


# ── Weather Series Collection ──────────────────────────────────────────────────

def collect_weather_series(
    series_id: int,
    series_slug: str,
    fidelity: int = DEFAULT_FIDELITY,
    max_events: int | None = None,
) -> Path:
    """
    Collect data for a weather series (control group).

    Weather series have many daily events under one Series.
    Comments live at the Series level; price data is per daily event.

    Steps:
      1. Fetch series metadata (includes list of child event IDs/slugs)
      2. Fetch comments from the Series level
      3. For each closed daily event, fetch price history for the top market
    """
    log.info("═══ Collecting weather series: %s (ID %s) ═══", series_slug, series_id)
    out = Path(POLYMARKET_OUTPUT_DIR) / series_slug
    out.mkdir(parents=True, exist_ok=True)

    # 1. Fetch series metadata to get child event list
    series_data = _get(f"{GAMMA_API_BASE}/series/{series_id}")
    meta_path = out / "series_metadata.json"
    # Save without the full events list (too large)
    meta_slim = {k: v for k, v in series_data.items() if k != "events"}
    meta_slim["event_count"] = len(series_data.get("events", []))
    meta_path.write_text(json.dumps(meta_slim, indent=2))
    log.info("Series has %d child events", meta_slim["event_count"])

    # 2. Fetch Series-level comments
    log.info("Fetching comments for Series %s…", series_id)
    comments = fetch_all_comments(series_id, parent_entity_type="Series")
    if comments:
        cdf = pd.DataFrame(comments)
        if "profile" in cdf.columns:
            cdf["user_name"] = cdf["profile"].apply(
                lambda p: p.get("name", "") if isinstance(p, dict) else ""
            )
            cdf["user_pseudonym"] = cdf["profile"].apply(
                lambda p: p.get("pseudonym", "") if isinstance(p, dict) else ""
            )
            cdf.drop(columns=["profile"], inplace=True)
        if "reactions" in cdf.columns:
            cdf.drop(columns=["reactions"], inplace=True)
        cpath = out / "comments.parquet"
        cdf.to_parquet(cpath, index=False)
        log.info("Saved %d comments → %s", len(cdf), cpath)
    else:
        log.warning("No comments found for series %s", series_slug)

    # 3. Fetch price history for closed daily events
    child_events = series_data.get("events", [])
    # Only collect closed events (resolved daily forecasts)
    closed_slugs = [
        ev["slug"] for ev in child_events
        if ev.get("slug")
    ]
    if max_events:
        closed_slugs = closed_slugs[:max_events]

    log.info("Fetching price data for %d daily events…", len(closed_slugs))
    all_prices = []
    for i, event_slug in enumerate(closed_slugs):
        try:
            event_data = fetch_event_by_slug(event_slug)
        except Exception:
            log.warning("  Skipping %s (fetch failed)", event_slug)
            continue

        if not event_data.get("closed"):
            continue  # skip open events

        markets = event_data.get("markets", [])
        if not markets:
            continue

        # Pick the first market and its YES token
        mkt = markets[0]
        token_ids_raw = mkt.get("clobTokenIds", "[]")
        token_ids = json.loads(token_ids_raw) if isinstance(token_ids_raw, str) else token_ids_raw
        if not token_ids:
            continue

        history = fetch_price_history(token_ids[0], fidelity=fidelity)
        if history:
            for pt in history:
                all_prices.append({
                    "t": pt["t"],
                    "p": pt["p"],
                    "event_slug": event_slug,
                    "market_id": mkt["id"],
                    "question": mkt.get("question", "")[:100],
                })

        if (i + 1) % 20 == 0:
            log.info("  Progress: %d/%d daily events", i + 1, len(closed_slugs))
        time.sleep(0.3)

    if all_prices:
        pdf = pd.DataFrame(all_prices)
        pdf["timestamp_utc"] = pd.to_datetime(pdf["t"], unit="s", utc=True)
        ppath = out / "prices_all_daily.parquet"
        pdf.to_parquet(ppath, index=False)
        log.info("Saved %d total price points across daily events → %s", len(pdf), ppath)
    else:
        log.warning("No price data collected for series %s", series_slug)

    log.info("═══ Done: %s ═══\n", series_slug)
    return out


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Polymarket data collector")
    parser.add_argument("--slug", type=str, help="Collect a single event by slug")
    parser.add_argument(
        "--list-events",
        action="store_true",
        help="List top active events by 24h volume (for discovery)",
    )
    parser.add_argument(
        "--fidelity",
        type=int,
        default=DEFAULT_FIDELITY,
        help=f"Minutes per price data point (default: {DEFAULT_FIDELITY})",
    )
    parser.add_argument(
        "--trades",
        action="store_true",
        help="Also fetch trade-level data (slower, more data)",
    )
    parser.add_argument(
        "--comments",
        action="store_true",
        help="Also fetch comment data for sentiment analysis",
    )
    parser.add_argument(
        "--weather",
        action="store_true",
        help="Also collect weather series (control group)",
    )
    parser.add_argument(
        "--weather-only",
        action="store_true",
        help="Only collect weather series (skip regular contracts)",
    )
    args = parser.parse_args()

    if args.list_events:
        events = list_active_events(limit=30)
        print(f"\n{'#':>3}  {'Volume 24h':>14}  {'Slug':<50}  Title")
        print("─" * 110)
        for i, ev in enumerate(events, 1):
            vol = ev.get("volume1wk", 0)
            print(f"{i:>3}  ${vol:>13,.0f}  {ev['slug']:<50}  {ev['title'][:50]}")
        return

    if args.slug:
        slugs = [args.slug]
    else:
        slugs = [c["slug"] for c in CONTRACTS]

    # Regular contracts (skip if --weather-only)
    if not args.weather_only:
        if not slugs:
            log.error("No contracts configured. Add entries to CONTRACTS in src/config.py")
            sys.exit(1)

        log.info("Collecting %d event(s): %s", len(slugs), ", ".join(slugs))

        # Build slug → series_id mapping from config
        slug_to_series = {c["slug"]: c.get("series_id") for c in CONTRACTS}

        for slug in slugs:
            try:
                collect_event(
                    slug,
                    fidelity=args.fidelity,
                    fetch_trades_flag=args.trades,
                    fetch_comments_flag=args.comments,
                    series_id=slug_to_series.get(slug),
                )
            except Exception:
                log.exception("Failed to collect '%s'", slug)

    # Weather series (control group)
    if args.weather or args.weather_only:
        for ws in WEATHER_SERIES:
            try:
                collect_weather_series(
                    series_id=ws["series_id"],
                    series_slug=ws["series_slug"],
                    fidelity=args.fidelity,
                )
            except Exception:
                log.exception("Failed to collect weather series '%s'", ws["series_slug"])


if __name__ == "__main__":
    main()

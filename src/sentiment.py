"""
Sentiment analysis and time-series aggregation for Polymarket comments.

Loads comment parquets, runs VADER sentiment on each comment body,
and aggregates into hourly buckets aligned with price data (DEFAULT_FIDELITY=60).

Outputs per-event:
  - sentiment_hourly.csv: timestamp_utc, sentiment_mean, sentiment_std,
                          comment_count (volume), positive_count, negative_count
  
Usage:
    python -m src.sentiment                         # process all collected events
    python -m src.sentiment --slug fed-decision-in-october  # single event
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import DEFAULT_FIDELITY, POLYMARKET_OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_comments(event_dir: Path) -> pd.DataFrame | None:
    """Load comments.parquet from an event directory."""
    cpath = event_dir / "comments.parquet"
    if not cpath.exists():
        log.warning("No comments.parquet in %s", event_dir)
        return None
    df = pd.read_parquet(cpath)
    if df.empty:
        log.warning("Empty comments file in %s", event_dir)
        return None
    return df


def score_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add VADER sentiment scores to a comments DataFrame.

    Adds columns: compound, pos, neu, neg
    The 'compound' score is the primary metric: [-1, +1].
    """
    analyzer = SentimentIntensityAnalyzer()

    scores = df["body"].fillna("").apply(
        lambda text: analyzer.polarity_scores(text)
    )
    scores_df = pd.DataFrame(scores.tolist(), index=df.index)
    return pd.concat([df, scores_df], axis=1)


def aggregate_hourly(
    df: pd.DataFrame,
    fidelity_minutes: int = DEFAULT_FIDELITY,
) -> pd.DataFrame:
    """
    Aggregate scored comments into fixed time buckets.

    Args:
        df: DataFrame with 'createdAt' (ISO timestamp) and 'compound' score.
        fidelity_minutes: Bucket size in minutes (default 60 = hourly).

    Returns:
        DataFrame indexed by bucket start time with columns:
          - sentiment_mean: mean compound score in bucket
          - sentiment_std: std of compound scores
          - comment_count: number of comments (volume signal)
          - positive_count: comments with compound > 0.05
          - negative_count: comments with compound < -0.05
          - neutral_count: comments with -0.05 <= compound <= 0.05
    """
    # Parse timestamps
    df = df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["createdAt"], utc=True)

    # Create time buckets
    freq = f"{fidelity_minutes}min"
    df["bucket"] = df["timestamp_utc"].dt.floor(freq)

    # Classify sentiment direction
    df["is_positive"] = df["compound"] > 0.05
    df["is_negative"] = df["compound"] < -0.05

    # Aggregate
    agg = df.groupby("bucket").agg(
        sentiment_mean=("compound", "mean"),
        sentiment_std=("compound", "std"),
        comment_count=("compound", "count"),
        positive_count=("is_positive", "sum"),
        negative_count=("is_negative", "sum"),
    ).reset_index()

    agg.rename(columns={"bucket": "timestamp_utc"}, inplace=True)
    agg["neutral_count"] = (
        agg["comment_count"] - agg["positive_count"] - agg["negative_count"]
    )
    # Fill NaN std (single-comment buckets) with 0
    agg["sentiment_std"] = agg["sentiment_std"].fillna(0)

    return agg


def process_event(event_dir: Path, fidelity_minutes: int = DEFAULT_FIDELITY) -> Path | None:
    """
    Full sentiment pipeline for one event directory:
      1. Load comments.parquet
      2. Score each comment with VADER
      3. Aggregate into hourly time series
      4. Save sentiment_hourly.csv

    Returns output path or None if no comments found.
    """
    slug = event_dir.name
    log.info("Processing sentiment: %s", slug)

    df = load_comments(event_dir)
    if df is None:
        return None

    # Filter out empty/null comments
    df = df[df["body"].notna() & (df["body"].str.strip() != "")]
    if df.empty:
        log.warning("No non-empty comments for %s", slug)
        return None

    log.info("  Scoring %d comments with VADER…", len(df))
    df = score_sentiment(df)

    log.info("  Aggregating into %d-min buckets…", fidelity_minutes)
    hourly = aggregate_hourly(df, fidelity_minutes)

    out_path = event_dir / "sentiment_hourly.csv"
    hourly.to_csv(out_path, index=False)
    log.info(
        "  Saved %d time buckets → %s (date range: %s to %s)",
        len(hourly),
        out_path,
        hourly["timestamp_utc"].min(),
        hourly["timestamp_utc"].max(),
    )
    return out_path


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run VADER sentiment analysis on Polymarket comments"
    )
    parser.add_argument(
        "--slug", type=str, help="Process a single event by slug"
    )
    parser.add_argument(
        "--fidelity",
        type=int,
        default=DEFAULT_FIDELITY,
        help=f"Aggregation bucket size in minutes (default: {DEFAULT_FIDELITY})",
    )
    args = parser.parse_args()

    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        log.error("No output directory found at %s. Run polymarket collector first.", base)
        sys.exit(1)

    if args.slug:
        dirs = [base / args.slug]
    else:
        dirs = sorted(d for d in base.iterdir() if d.is_dir())

    if not dirs:
        log.error("No event directories found in %s", base)
        sys.exit(1)

    processed = 0
    for event_dir in dirs:
        if not event_dir.is_dir():
            continue
        result = process_event(event_dir, args.fidelity)
        if result:
            processed += 1

    log.info("Done. Processed %d/%d events.", processed, len(dirs))


if __name__ == "__main__":
    main()

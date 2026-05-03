"""
Visualization module for Polymarket sentiment analysis research.

Generates publication-quality plots for ASONAM 2026 paper:
  1. Price + Sentiment overlay (dual-axis time series)
  2. Cross-correlation at lags (lead/lag relationship)
  3. Comment volume heatmap (discourse intensity over time)
  4. Sentiment distribution by category (box plots)
  5. Price volatility vs sentiment divergence (scatter)
  6. Decoupling event detection (highlight anomalies)

Usage:
    python -m src.plots                          # all collected events
    python -m src.plots --slug fed-decision-in-october   # single event
    python -m src.plots --cross-category         # cross-category comparison
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator

from src.config import DEFAULT_FIDELITY, POLYMARKET_OUTPUT_DIR, CONTRACTS, WEATHER_SERIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Style ──────────────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "price": "#1f77b4",
    "sentiment": "#d62728",
    "volume": "#2ca02c",
    "positive": "#2ca02c",
    "negative": "#d62728",
    "neutral": "#7f7f7f",
}
CATEGORY_COLORS = {
    "politics": "#1f77b4",
    "economics": "#ff7f0e",
    "geopolitics": "#d62728",
    "crypto": "#9467bd",
    "weather": "#2ca02c",
}
FIG_DPI = 150
SAVE_FORMAT = "png"

def load_sentiment(event_dir: Path) -> pd.DataFrame | None:
    """Load sentiment_hourly.csv from an event directory."""
    path = event_dir / "sentiment_hourly.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    return df


def load_price_series(event_dir: Path) -> pd.DataFrame | None:
    """
    Load and merge all YES-outcome price parquets into a single time series.
    For multi-market events (e.g. presidential with many candidates),
    returns the market with the most price points (typically the leading candidate).
    Also handles weather series format (prices_all_daily.parquet).
    """
    # Check for weather series format first
    weather_path = event_dir / "prices_all_daily.parquet"
    if weather_path.exists():
        df = pd.read_parquet(weather_path)
        if df.empty:
            return None
        df = df.copy()
        if "timestamp_utc" not in df.columns and "t" in df.columns:
            df["timestamp_utc"] = pd.to_datetime(df["t"], unit="s", utc=True)
        df["price"] = df["p"].astype(float)
        return df[["timestamp_utc", "price"]].sort_values("timestamp_utc").reset_index(drop=True)

    yes_files = sorted(event_dir.glob("prices_mkt*_yes.parquet"))
    if not yes_files:
        return None

    # Pick the market with the most data points
    best_df = None
    best_len = 0
    for f in yes_files:
        df = pd.read_parquet(f)
        if len(df) > best_len:
            best_df = df
            best_len = len(df)

    if best_df is None or best_df.empty:
        return None

    best_df = best_df.copy()
    # Normalize column names — expect 't' (unix timestamp) and 'p' (price)
    if "t" in best_df.columns and "p" in best_df.columns:
        best_df["timestamp_utc"] = pd.to_datetime(best_df["t"], unit="s", utc=True)
        best_df["price"] = best_df["p"].astype(float)
    elif "timestamp_utc" not in best_df.columns:
        # Try first two columns as t, p
        best_df.columns = ["t", "p"]
        best_df["timestamp_utc"] = pd.to_datetime(best_df["t"], unit="s", utc=True)
        best_df["price"] = best_df["p"].astype(float)

    return best_df[["timestamp_utc", "price"]].sort_values("timestamp_utc").reset_index(drop=True)


def load_event_metadata(event_dir: Path) -> dict | None:
    """Load event_metadata.json or series_metadata.json."""
    for name in ("event_metadata.json", "series_metadata.json"):
        path = event_dir / name
        if path.exists():
            with open(path) as f:
                return json.load(f)
    return None


def get_event_title(event_dir: Path) -> str:
    """Get a readable title for the event."""
    meta = load_event_metadata(event_dir)
    if meta and "title" in meta:
        return meta["title"]
    return event_dir.name.replace("-", " ").title()


# ── Plot 1: Price + Sentiment Overlay ─────────────────────────────────────────

def plot_price_sentiment_overlay(event_dir: Path, save: bool = True) -> plt.Figure | None:
    """
    Dual-axis time series: price on left Y-axis, sentiment on right Y-axis.
    Comment volume shown as bar chart at bottom.
    """
    sentiment = load_sentiment(event_dir)
    prices = load_price_series(event_dir)

    if sentiment is None or prices is None:
        log.warning("Missing data for overlay plot: %s", event_dir.name)
        return None

    title = get_event_title(event_dir)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), height_ratios=[3, 1],
        sharex=True, gridspec_kw={"hspace": 0.05}
    )

    # Top panel: price + sentiment
    ax1.plot(
        prices["timestamp_utc"], prices["price"],
        color=COLORS["price"], linewidth=1.2, alpha=0.9, label="Price (YES)"
    )
    ax1.set_ylabel("Price ($)", color=COLORS["price"], fontsize=11)
    ax1.tick_params(axis="y", labelcolor=COLORS["price"])
    ax1.set_ylim(0, 1.05)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(
        sentiment["timestamp_utc"], sentiment["sentiment_mean"],
        color=COLORS["sentiment"], linewidth=1.0, alpha=0.7, label="Sentiment (mean)"
    )
    # Add sentiment std as shaded region
    ax1_twin.fill_between(
        sentiment["timestamp_utc"],
        sentiment["sentiment_mean"] - sentiment["sentiment_std"],
        sentiment["sentiment_mean"] + sentiment["sentiment_std"],
        color=COLORS["sentiment"], alpha=0.1,
    )
    ax1_twin.set_ylabel("Sentiment (compound)", color=COLORS["sentiment"], fontsize=11)
    ax1_twin.tick_params(axis="y", labelcolor=COLORS["sentiment"])
    ax1_twin.set_ylim(-1, 1)

    ax1.set_title(f"{title}\nPrice vs. Sentiment Over Time", fontsize=13, fontweight="bold")

    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    # Bottom panel: comment volume
    ax2.bar(
        sentiment["timestamp_utc"], sentiment["comment_count"],
        width=pd.Timedelta(hours=1), color=COLORS["volume"], alpha=0.6,
    )
    ax2.set_ylabel("Comments/hr", fontsize=11)
    ax2.set_xlabel("Date (UTC)", fontsize=11)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())

    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if save:
        out = event_dir / "plot_price_sentiment_overlay.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("  Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 2: Cross-Correlation (Lead/Lag Analysis) ─────────────────────────────

def plot_cross_correlation(event_dir: Path, max_lag_hours: int = 48, save: bool = True) -> plt.Figure | None:
    """
    Cross-correlation between price returns and sentiment at different lags.
    Positive lag = sentiment leads price (crowd wisdom).
    Negative lag = price leads sentiment (information asymmetry / insider signal).
    """
    sentiment = load_sentiment(event_dir)
    prices = load_price_series(event_dir)

    if sentiment is None or prices is None:
        log.warning("Missing data for cross-correlation: %s", event_dir.name)
        return None

    # Align on hourly grid
    prices_hourly = prices.set_index("timestamp_utc").resample("1h").last().dropna()
    prices_hourly["returns"] = prices_hourly["price"].pct_change()

    sent_indexed = sentiment.set_index("timestamp_utc")["sentiment_mean"]

    # Find overlapping time range
    common_idx = prices_hourly.index.intersection(sent_indexed.index)
    if len(common_idx) < max_lag_hours * 2:
        log.warning("Insufficient overlapping data for cross-correlation: %s", event_dir.name)
        return None

    returns = prices_hourly.loc[common_idx, "returns"].dropna()
    sent = sent_indexed.reindex(returns.index).dropna()

    # Reindex to common
    common = returns.index.intersection(sent.index)
    returns = returns.loc[common].values
    sent = sent.loc[common].values

    if len(returns) < max_lag_hours * 2:
        log.warning("Too few aligned points for cross-correlation: %s", event_dir.name)
        return None

    # Compute cross-correlation at each lag
    lags = range(-max_lag_hours, max_lag_hours + 1)
    correlations = []
    n = len(returns)
    for lag in lags:
        if lag >= 0:
            r = returns[lag:]
            s = sent[:n - lag] if lag > 0 else sent
        else:
            r = returns[:n + lag]
            s = sent[-lag:]
        if len(r) < 10:
            correlations.append(0)
            continue
        corr = np.corrcoef(r, s)[0, 1] if np.std(r) > 0 and np.std(s) > 0 else 0
        correlations.append(corr if np.isfinite(corr) else 0)

    title = get_event_title(event_dir)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(list(lags), correlations, width=0.8, color=COLORS["price"], alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")

    # Significance bounds (approximate 95% CI)
    sig_bound = 1.96 / np.sqrt(len(common))
    ax.axhline(sig_bound, color="red", linewidth=0.7, linestyle=":", label=f"95% CI (±{sig_bound:.3f})")
    ax.axhline(-sig_bound, color="red", linewidth=0.7, linestyle=":")

    # Annotate peak
    peak_idx = np.argmax(np.abs(correlations))
    peak_lag = list(lags)[peak_idx]
    peak_corr = correlations[peak_idx]
    ax.annotate(
        f"Peak: lag={peak_lag}h, r={peak_corr:.3f}",
        xy=(peak_lag, peak_corr),
        xytext=(peak_lag + 5, peak_corr + 0.02),
        fontsize=9, color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=0.8),
    )

    ax.set_xlabel("Lag (hours) — positive = sentiment leads price", fontsize=11)
    ax.set_ylabel("Pearson Correlation", fontsize=11)
    ax.set_title(f"{title}\nCross-Correlation: Sentiment vs. Price Returns", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(-max_lag_hours - 1, max_lag_hours + 1)
    fig.tight_layout()

    if save:
        out = event_dir / "plot_cross_correlation.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("  Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 3: Sentiment Composition Stacked Area ────────────────────────────────

def plot_sentiment_composition(event_dir: Path, save: bool = True) -> plt.Figure | None:
    """
    Stacked area chart showing positive/neutral/negative comment proportions over time.
    Rolling window smoothing for readability.
    """
    sentiment = load_sentiment(event_dir)
    if sentiment is None:
        return None

    title = get_event_title(event_dir)

    # Compute proportions
    df = sentiment.copy()
    total = df["comment_count"].replace(0, 1)  # avoid div by zero
    df["pct_positive"] = df["positive_count"] / total
    df["pct_negative"] = df["negative_count"] / total
    df["pct_neutral"] = df["neutral_count"] / total

    # Rolling smooth (24h window)
    window = min(24, len(df) // 4) if len(df) > 24 else max(1, len(df) // 4)
    df["pct_positive_smooth"] = df["pct_positive"].rolling(window, min_periods=1, center=True).mean()
    df["pct_negative_smooth"] = df["pct_negative"].rolling(window, min_periods=1, center=True).mean()
    df["pct_neutral_smooth"] = df["pct_neutral"].rolling(window, min_periods=1, center=True).mean()

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.stackplot(
        df["timestamp_utc"],
        df["pct_positive_smooth"],
        df["pct_neutral_smooth"],
        df["pct_negative_smooth"],
        labels=["Positive", "Neutral", "Negative"],
        colors=[COLORS["positive"], COLORS["neutral"], COLORS["negative"]],
        alpha=0.7,
    )

    ax.set_ylabel("Proportion of Comments", fontsize=11)
    ax.set_xlabel("Date (UTC)", fontsize=11)
    ax.set_title(f"{title}\nSentiment Composition Over Time (24h rolling)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if save:
        out = event_dir / "plot_sentiment_composition.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("  Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 4: Discourse Intensity vs Price Volatility ───────────────────────────

def plot_volume_vs_volatility(event_dir: Path, save: bool = True) -> plt.Figure | None:
    """
    Scatter plot: hourly comment volume vs price volatility (absolute returns).
    Tests whether high discourse periods coincide with high volatility.
    """
    sentiment = load_sentiment(event_dir)
    prices = load_price_series(event_dir)

    if sentiment is None or prices is None:
        return None

    title = get_event_title(event_dir)

    # Compute hourly volatility
    prices_hourly = prices.set_index("timestamp_utc").resample("1h").last().dropna()
    prices_hourly["abs_return"] = prices_hourly["price"].pct_change().abs()

    # Merge
    sent_indexed = sentiment.set_index("timestamp_utc")
    merged = prices_hourly.join(sent_indexed[["comment_count"]], how="inner").dropna()

    if len(merged) < 20:
        log.warning("Too few points for volume vs volatility: %s", event_dir.name)
        return None

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        merged["comment_count"],
        merged["abs_return"],
        alpha=0.4, s=15, c=COLORS["price"], edgecolors="none"
    )

    # Trend line
    x = merged["comment_count"].values
    y = merged["abs_return"].values
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    if mask.sum() > 10:
        z = np.polyfit(np.log1p(x[mask]), y[mask], 1)
        x_fit = np.linspace(x[mask].min(), x[mask].max(), 100)
        ax.plot(x_fit, np.polyval(z, np.log1p(x_fit)), color="red", linewidth=1.5, linestyle="--", label="Log trend")

    ax.set_xlabel("Comments per Hour", fontsize=11)
    ax.set_ylabel("|Price Return| (hourly)", fontsize=11)
    ax.set_title(f"{title}\nDiscourse Volume vs. Price Volatility", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save:
        out = event_dir / "plot_volume_vs_volatility.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("  Saved: %s", out)
        plt.close(fig)

    return fig


# ── Helper: compute cross-correlation array ───────────────────────────────────

def _compute_xcorr(r_vals, s_vals, max_lag):
    """Compute cross-correlation at each lag from -max_lag to +max_lag."""
    n = len(r_vals)
    lags = range(-max_lag, max_lag + 1)
    correlations = []
    for lag in lags:
        if lag >= 0:
            r = r_vals[lag:]
            s = s_vals[:n - lag] if lag > 0 else s_vals
        else:
            r = r_vals[:n + lag]
            s = s_vals[-lag:]
        if len(r) < 10 or np.std(r) == 0 or np.std(s) == 0:
            correlations.append(0.0)
            continue
        corr = np.corrcoef(r, s)[0, 1]
        correlations.append(corr if np.isfinite(corr) else 0.0)
    return list(lags), correlations


def _build_slug_to_category():
    """Build slug → category mapping from config."""
    mapping = {}
    for c in CONTRACTS:
        mapping[c["slug"]] = c["category"]
    for w in WEATHER_SERIES:
        mapping[w["series_slug"]] = "weather"
    return mapping


def _load_aligned_data(event_dir, max_lag_hours=48):
    """Load price returns and sentiment, aligned on hourly grid. Returns (r_vals, s_vals, n_common) or None."""
    sentiment = load_sentiment(event_dir)
    prices = load_price_series(event_dir)
    if sentiment is None or prices is None:
        return None

    prices_hourly = prices.set_index("timestamp_utc").resample("1h").last().dropna()
    prices_hourly["returns"] = prices_hourly["price"].pct_change()
    sent_indexed = sentiment.set_index("timestamp_utc")["sentiment_mean"]

    common = prices_hourly.index.intersection(sent_indexed.index)
    if len(common) < max_lag_hours * 2:
        return None

    returns = prices_hourly.loc[common, "returns"].dropna()
    sent = sent_indexed.reindex(returns.index).dropna()
    common_final = returns.index.intersection(sent.index)
    r_vals = returns.loc[common_final].values
    s_vals = sent.loc[common_final].values

    if len(r_vals) < max_lag_hours * 2:
        return None
    return r_vals, s_vals, len(common_final)


# ── Plot 5: Cross-Category Sentiment Comparison (Violin + Swarm) ──────────────

def plot_category_comparison(save: bool = True) -> plt.Figure | None:
    """
    Violin plot comparing sentiment distributions across categories,
    with per-event means overlaid as labeled points.
    """
    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        return None

    slug_to_category = _build_slug_to_category()

    # Collect per-event summary stats
    event_summaries = []
    for event_dir in sorted(base.iterdir()):
        if not event_dir.is_dir():
            continue
        cat = slug_to_category.get(event_dir.name, "unknown")
        sentiment = load_sentiment(event_dir)
        if sentiment is None:
            continue
        total_comments = sentiment["comment_count"].sum()
        if total_comments < 10:
            continue
        event_summaries.append({
            "category": cat,
            "slug": event_dir.name,
            "mean_sentiment": sentiment["sentiment_mean"].mean(),
            "std_sentiment": sentiment["sentiment_mean"].std(),
            "total_comments": total_comments,
            "pct_negative": (sentiment["negative_count"].sum() / total_comments) * 100,
            "pct_positive": (sentiment["positive_count"].sum() / total_comments) * 100,
        })

    if not event_summaries:
        return None

    df = pd.DataFrame(event_summaries)
    cat_order = ["politics", "economics", "geopolitics", "crypto", "weather"]
    df["category"] = pd.Categorical(df["category"], categories=cat_order, ordered=True)
    df = df.dropna(subset=["category"]).sort_values("category")

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    # Panel 1: Mean sentiment per event
    categories_present = [c for c in cat_order if c in df["category"].values]
    for i, cat in enumerate(categories_present):
        cat_df = df[df["category"] == cat]
        x = [i] * len(cat_df)
        axes[0].scatter(x, cat_df["mean_sentiment"], color=CATEGORY_COLORS[cat],
                        s=cat_df["total_comments"] / cat_df["total_comments"].max() * 300 + 30,
                        alpha=0.7, edgecolors="white", linewidth=0.5, zorder=3)
        for _, row in cat_df.iterrows():
            label = row["slug"].replace("-", " ")[:20]
            axes[0].annotate(label, (i, row["mean_sentiment"]),
                            fontsize=6, ha="center", va="bottom",
                            xytext=(0, 5), textcoords="offset points")

    axes[0].set_xticks(range(len(categories_present)))
    axes[0].set_xticklabels([c.title() for c in categories_present], fontsize=10)
    axes[0].axhline(0, color="gray", linewidth=0.5, linestyle="--")
    axes[0].set_ylabel("Mean Hourly Sentiment", fontsize=11)
    axes[0].set_title("Avg. Sentiment by Event\n(bubble size = comment volume)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: % Negative comments (key for insider trading detection)
    for i, cat in enumerate(categories_present):
        cat_df = df[df["category"] == cat]
        axes[1].barh(
            [f"{r['slug'].replace('-',' ')[:25]}" for _, r in cat_df.iterrows()],
            cat_df["pct_negative"],
            color=CATEGORY_COLORS[cat], alpha=0.7, edgecolor="white"
        )

    axes[1].set_xlabel("% Negative Comments", fontsize=11)
    axes[1].set_title("Negative Sentiment Rate\n(higher = more contentious discourse)", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=7)

    # Panel 3: Sentiment volatility (std of hourly means)
    for i, cat in enumerate(categories_present):
        cat_df = df[df["category"] == cat]
        axes[2].barh(
            [f"{r['slug'].replace('-',' ')[:25]}" for _, r in cat_df.iterrows()],
            cat_df["std_sentiment"],
            color=CATEGORY_COLORS[cat], alpha=0.7, edgecolor="white"
        )

    axes[2].set_xlabel("Sentiment Volatility (σ of hourly mean)", fontsize=11)
    axes[2].set_title("Sentiment Instability\n(higher = more mood swings)", fontsize=11, fontweight="bold")
    axes[2].tick_params(axis="y", labelsize=7)

    # Shared legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=CATEGORY_COLORS[c], alpha=0.7, label=c.title())
                       for c in categories_present]
    fig.legend(handles=legend_elements, loc="lower center", ncol=len(categories_present),
               fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Cross-Category Sentiment Analysis", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        out = Path(POLYMARKET_OUTPUT_DIR) / "plot_category_comparison.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 6: Averaged Cross-Correlation Curves by Category ────────────────────

def plot_avg_crosscorr_by_category(max_lag_hours: int = 48, save: bool = True) -> plt.Figure | None:
    """
    Average cross-correlation curve for each category.
    If weather (control) is flat while treatment categories show asymmetric peaks,
    that's evidence of information asymmetry.
    """
    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        return None

    slug_to_category = _build_slug_to_category()

    # Collect cross-correlation curves grouped by category
    category_curves = {}
    for event_dir in sorted(base.iterdir()):
        if not event_dir.is_dir():
            continue
        cat = slug_to_category.get(event_dir.name, "unknown")
        aligned = _load_aligned_data(event_dir, max_lag_hours)
        if aligned is None:
            continue
        r_vals, s_vals, _ = aligned
        lags, corrs = _compute_xcorr(r_vals, s_vals, max_lag_hours)
        if cat not in category_curves:
            category_curves[cat] = []
        category_curves[cat].append(corrs)

    if not category_curves:
        return None

    fig, ax = plt.subplots(figsize=(14, 6))
    lags_arr = np.array(lags)

    for cat in ["politics", "economics", "geopolitics", "crypto", "weather"]:
        if cat not in category_curves:
            continue
        curves = np.array(category_curves[cat])
        mean_curve = curves.mean(axis=0)
        if len(curves) > 1:
            std_curve = curves.std(axis=0)
            ax.fill_between(lags_arr, mean_curve - std_curve, mean_curve + std_curve,
                           color=CATEGORY_COLORS[cat], alpha=0.1)
        ax.plot(lags_arr, mean_curve, color=CATEGORY_COLORS[cat], linewidth=2,
                label=f"{cat.title()} (n={len(curves)})", alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Lag (hours)\n← Price moves first (info asymmetry) | Sentiment moves first (crowd wisdom) →",
                  fontsize=11)
    ax.set_ylabel("Avg. Pearson Correlation", fontsize=11)
    ax.set_title("Average Cross-Correlation by Category\nSentiment vs. Price Returns",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(-max_lag_hours, max_lag_hours)
    fig.tight_layout()

    if save:
        out = Path(POLYMARKET_OUTPUT_DIR) / "plot_avg_crosscorr_by_category.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 7: Lead/Lag Summary with Correlation Strength ────────────────────────

def plot_leadlag_summary(max_lag_hours: int = 48, save: bool = True) -> plt.Figure | None:
    """
    Scatter plot: peak lag (x) vs peak correlation strength (y) per event.
    Colored by category, sized by comment volume. Quadrant interpretation:
      Top-left: strong price-leads-sentiment (information asymmetry)
      Top-right: strong sentiment-leads-price (crowd wisdom)
    """
    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        return None

    slug_to_category = _build_slug_to_category()

    results = []
    for event_dir in sorted(base.iterdir()):
        if not event_dir.is_dir():
            continue
        cat = slug_to_category.get(event_dir.name, "unknown")
        aligned = _load_aligned_data(event_dir, max_lag_hours)
        if aligned is None:
            continue
        r_vals, s_vals, n_common = aligned
        lags, corrs = _compute_xcorr(r_vals, s_vals, max_lag_hours)

        peak_idx = np.argmax(np.abs(corrs))
        sentiment = load_sentiment(event_dir)
        total_comments = sentiment["comment_count"].sum() if sentiment is not None else 100

        results.append({
            "slug": event_dir.name,
            "category": cat,
            "peak_lag": lags[peak_idx],
            "peak_corr": corrs[peak_idx],
            "abs_peak_corr": abs(corrs[peak_idx]),
            "total_comments": total_comments,
            "n_aligned": n_common,
        })

    if not results:
        return None

    df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(12, 7))

    for cat in ["politics", "economics", "geopolitics", "crypto", "weather"]:
        cat_df = df[df["category"] == cat]
        if cat_df.empty:
            continue
        sizes = np.clip(cat_df["total_comments"] / 100, 30, 500)
        ax.scatter(cat_df["peak_lag"], cat_df["abs_peak_corr"],
                   s=sizes, c=CATEGORY_COLORS[cat], alpha=0.7,
                   edgecolors="white", linewidth=0.5, label=cat.title(), zorder=3)

        for _, row in cat_df.iterrows():
            label = row["slug"].replace("-", " ")[:22]
            ax.annotate(label, (row["peak_lag"], row["abs_peak_corr"]),
                       fontsize=6.5, ha="center", va="bottom",
                       xytext=(0, 6), textcoords="offset points")

    ax.axvline(0, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_xlabel("Peak Correlation Lag (hours)\n← Price leads (info asymmetry) | Sentiment leads (crowd wisdom) →",
                  fontsize=11)
    ax.set_ylabel("|Peak Correlation|", fontsize=11)
    ax.set_title("Lead/Lag Analysis: Where Does Each Market Fall?\n(bubble size = comment volume)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save:
        out = Path(POLYMARKET_OUTPUT_DIR) / "plot_leadlag_summary.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 8: Comment Volume Timeline Across All Events ─────────────────────────

def plot_discourse_timeline(save: bool = True) -> plt.Figure | None:
    """
    Stacked area chart of daily comment volume across all events.
    Shows which events drove discourse at different times.
    """
    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        return None

    slug_to_category = _build_slug_to_category()

    # Collect daily comment counts per event
    daily_counts = {}
    for event_dir in sorted(base.iterdir()):
        if not event_dir.is_dir():
            continue
        sentiment = load_sentiment(event_dir)
        if sentiment is None:
            continue
        df = sentiment.copy()
        df["date"] = pd.to_datetime(df["timestamp_utc"]).dt.date
        daily = df.groupby("date")["comment_count"].sum()
        if daily.sum() < 50:
            continue
        cat = slug_to_category.get(event_dir.name, "unknown")
        short_name = event_dir.name.replace("-", " ")[:25]
        daily_counts[f"{short_name} [{cat[:4]}]"] = daily

    if not daily_counts:
        return None

    combined = pd.DataFrame(daily_counts).fillna(0)
    combined.index = pd.to_datetime(combined.index)
    combined = combined.sort_index()

    # Rolling smooth 3-day
    combined = combined.rolling(3, min_periods=1, center=True).mean()

    fig, ax = plt.subplots(figsize=(16, 6))

    # Color by category
    colors = []
    for col in combined.columns:
        for cat, color in CATEGORY_COLORS.items():
            if cat[:4] in col:
                colors.append(color)
                break
        else:
            colors.append("#999999")

    ax.stackplot(combined.index, *[combined[c] for c in combined.columns],
                 labels=combined.columns, colors=colors, alpha=0.7)

    ax.set_ylabel("Comments per Day (3-day rolling)", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_title("Discourse Volume Timeline Across All Markets", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=6, ncol=2, framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if save:
        out = Path(POLYMARKET_OUTPUT_DIR) / "plot_discourse_timeline.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("Saved: %s", out)
        plt.close(fig)

    return fig


# ── Plot 9: Volatility-Sentiment Correlation Matrix by Category ──────────────

def plot_volatility_sentiment_matrix(save: bool = True) -> plt.Figure | None:
    """
    Grouped bar chart showing the correlation between comment volume
    and price volatility for each event, grouped by category.
    High correlation = discourse tracks market turbulence.
    """
    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        return None

    slug_to_category = _build_slug_to_category()

    results = []
    for event_dir in sorted(base.iterdir()):
        if not event_dir.is_dir():
            continue

        sentiment = load_sentiment(event_dir)
        prices = load_price_series(event_dir)
        if sentiment is None or prices is None:
            continue

        cat = slug_to_category.get(event_dir.name, "unknown")

        # Align hourly
        prices_hourly = prices.set_index("timestamp_utc").resample("1h").last().dropna()
        prices_hourly["abs_return"] = prices_hourly["price"].pct_change().abs()
        sent_indexed = sentiment.set_index("timestamp_utc")

        merged = prices_hourly.join(sent_indexed[["comment_count", "sentiment_mean"]], how="inner").dropna()
        if len(merged) < 30:
            continue

        # Correlation: comment volume vs price volatility
        vol_corr = np.corrcoef(merged["comment_count"].values, merged["abs_return"].values)[0, 1]
        # Correlation: sentiment level vs price returns
        sent_price_corr = np.corrcoef(merged["sentiment_mean"].values,
                                       prices_hourly.reindex(merged.index)["price"].pct_change().fillna(0).values)[0, 1]

        if not np.isfinite(vol_corr):
            vol_corr = 0
        if not np.isfinite(sent_price_corr):
            sent_price_corr = 0

        results.append({
            "slug": event_dir.name,
            "category": cat,
            "vol_discourse_corr": vol_corr,
            "sent_price_corr": sent_price_corr,
        })

    if not results:
        return None

    df = pd.DataFrame(results)
    cat_order = ["politics", "economics", "geopolitics", "crypto", "weather"]
    df["category"] = pd.Categorical(df["category"], categories=cat_order, ordered=True)
    df = df.sort_values(["category", "slug"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Volume-Volatility correlation
    colors = [CATEGORY_COLORS.get(r["category"], "#999") for _, r in df.iterrows()]
    labels = [r["slug"].replace("-", " ")[:28] for _, r in df.iterrows()]
    y_pos = range(len(df))

    ax1.barh(y_pos, df["vol_discourse_corr"], color=colors, alpha=0.7, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7)
    ax1.axvline(0, color="black", linewidth=0.5)
    ax1.set_xlabel("Correlation", fontsize=11)
    ax1.set_title("Comment Volume ↔ Price Volatility\n(do people talk more when prices swing?)",
                  fontsize=11, fontweight="bold")

    # Right: Sentiment-Price correlation
    ax2.barh(y_pos, df["sent_price_corr"], color=colors, alpha=0.7, edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7)
    ax2.axvline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Correlation", fontsize=11)
    ax2.set_title("Sentiment Level ↔ Price Returns\n(does mood track market direction?)",
                  fontsize=11, fontweight="bold")

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=CATEGORY_COLORS[c], alpha=0.7, label=c.title())
                       for c in cat_order if c in df["category"].values]
    fig.legend(handles=legend_elements, loc="lower center", ncol=len(legend_elements),
               fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Market-Level Correlation Analysis", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        out = Path(POLYMARKET_OUTPUT_DIR) / "plot_correlation_matrix.png"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        log.info("Saved: %s", out)
        plt.close(fig)

    return fig


# ── Generate All Plots for an Event ───────────────────────────────────────────

def generate_event_plots(event_dir: Path) -> int:
    """Generate all per-event plots. Returns count of plots created."""
    slug = event_dir.name
    log.info("Generating plots for: %s", slug)

    count = 0
    if plot_price_sentiment_overlay(event_dir):
        count += 1
    if plot_cross_correlation(event_dir):
        count += 1
    if plot_sentiment_composition(event_dir):
        count += 1
    if plot_volume_vs_volatility(event_dir):
        count += 1

    return count


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate research plots for Polymarket sentiment analysis"
    )
    parser.add_argument("--slug", type=str, help="Generate plots for a single event")
    parser.add_argument("--cross-category", action="store_true", help="Generate cross-category comparison plots")
    parser.add_argument("--no-show", action="store_true", help="Don't display plots (just save)")
    args = parser.parse_args()

    base = Path(POLYMARKET_OUTPUT_DIR)
    if not base.exists():
        log.error("No output directory at %s. Run collector + sentiment first.", base)
        sys.exit(1)

    total_plots = 0

    if args.slug:
        event_dir = base / args.slug
        if not event_dir.is_dir():
            log.error("Event directory not found: %s", event_dir)
            sys.exit(1)
        total_plots += generate_event_plots(event_dir)
    else:
        # All events
        for event_dir in sorted(base.iterdir()):
            if event_dir.is_dir():
                total_plots += generate_event_plots(event_dir)

    # Cross-category plots (always generate if enough data)
    if args.cross_category or not args.slug:
        if plot_category_comparison():
            total_plots += 1
        if plot_avg_crosscorr_by_category():
            total_plots += 1
        if plot_leadlag_summary():
            total_plots += 1
        if plot_discourse_timeline():
            total_plots += 1
        if plot_volatility_sentiment_matrix():
            total_plots += 1

    log.info("Done. Generated %d plots total.", total_plots)


if __name__ == "__main__":
    main()

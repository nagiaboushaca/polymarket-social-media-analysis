"""
Contract definitions and API configuration for data collection.

To add a new contract:
  1. Find the event on polymarket.com
  2. Extract the slug from the URL (e.g. polymarket.com/event/fed-decision-in-october → "fed-decision-in-october")
  3. Add an entry to CONTRACTS below with the slug and relevant X search keywords
"""

# ── API Base URLs ──────────────────────────────────────────────────────────────
GAMMA_API_BASE = "https://gamma-api.polymarket.com"
CLOB_API_BASE = "https://clob.polymarket.com"
DATA_API_BASE = "https://data-api.polymarket.com"

# ── Price History Settings ─────────────────────────────────────────────────────
# fidelity = number of minutes per data point (60 = hourly, 15 = 15-min)
DEFAULT_FIDELITY = 60  # hourly price snapshots

# ── Contracts to Collect ───────────────────────────────────────────────────────
# Each entry defines an event slug (for Gamma API lookup) and X search keywords
# for later tweet collection. The Polymarket collector uses only the slug;
# the X collector will use the keywords.
#
# Categories help with cross-category comparison in the analysis phase.

CONTRACTS = [
    # ── Elections / Politics (HIGH insider-trading potential) ───────────────────
    {
        "slug": "presidential-election-winner-2024",
        "category": "politics",
        "x_keywords": ["polymarket trump", "trump prediction market", "trump election odds"],
        "notes": "Flagship 2024 election contract — 142K comments, $3.7B volume",
    },
    {
        "slug": "presidential-election-popular-vote-winner-2024",
        "category": "politics",
        "x_keywords": ["popular vote polymarket", "popular vote prediction market"],
        "notes": "Popular vote companion to presidential election — 4552 comments, $628M volume",
    },
    {
        "slug": "democratic-nominee-2024",
        "category": "politics",
        "x_keywords": ["democratic nominee polymarket", "dem nominee prediction market"],
        "notes": "Dem primary — 2487 comments, $328M volume",
    },
    {
        "slug": "next-prime-minster-of-canada",
        "category": "politics",
        "x_keywords": ["canada PM polymarket", "canada prime minister prediction market"],
        "notes": "Canada PM election — 39K comments, $121M volume",
    },
    {
        "slug": "poland-presidential-election",
        "category": "politics",
        "x_keywords": ["poland election polymarket", "poland president prediction market"],
        "notes": "Poland presidential — 26K comments, $129M volume",
    },

    # ── Federal Reserve / Economics (HIGH insider-trading potential) ────────────
    {
        "slug": "fed-decision-in-october",
        "category": "economics",
        "series_id": 35,
        "x_keywords": ["polymarket fed", "fed rate cut prediction", "FOMC polymarket"],
        "notes": "Oct FOMC — 6519 comments at series level, $252M volume",
    },
    {
        "slug": "fed-decision-in-january",
        "category": "economics",
        "series_id": 35,
        "x_keywords": ["polymarket fed january", "fed rate decision january"],
        "notes": "Jan FOMC — 1369 comments, $659M volume",
    },
    {
        "slug": "who-will-trump-nominate-as-fed-chair",
        "category": "economics",
        "x_keywords": ["fed chair nomination polymarket", "trump fed chair"],
        "notes": "Fed Chair nomination — 2001 comments, $617M volume",
    },
    {
        "slug": "fed-decision-in-december",
        "category": "economics",
        "series_id": 35,
        "x_keywords": ["polymarket fed december", "fed rate cut december"],
        "notes": "Dec FOMC — 1893 comments, $394M volume",
    },
    {
        "slug": "fed-decision-in-september",
        "category": "economics",
        "series_id": 35,
        "x_keywords": ["polymarket fed september", "fed rate september"],
        "notes": "Sep FOMC — 6518 comments, $221M volume",
    },

    # ── Geopolitics / Military (insider potential: intelligence, diplomacy) ────
    {
        "slug": "us-forces-enter-iran-by",
        "category": "geopolitics",
        "x_keywords": ["iran war polymarket", "us iran military prediction market"],
        "notes": "US-Iran military — 12K comments, $367M volume",
    },
    {
        "slug": "us-x-iran-ceasefire-by",
        "category": "geopolitics",
        "x_keywords": ["iran ceasefire polymarket", "us iran ceasefire prediction"],
        "notes": "US-Iran ceasefire — 7110 comments, $280M volume",
    },
    {
        "slug": "russia-x-ukraine-ceasefire-in-2025",
        "category": "geopolitics",
        "x_keywords": ["ukraine ceasefire polymarket", "russia ukraine peace prediction"],
        "notes": "Russia-Ukraine ceasefire — 20K comments, $74M volume",
    },

    # ── Crypto / Tech (insider potential: whale activity, project insiders) ────
    {
        "slug": "what-price-will-bitcoin-hit-in-2025",
        "category": "crypto",
        "x_keywords": ["bitcoin price polymarket", "btc prediction market 2025"],
        "notes": "Bitcoin price targets — 5698 comments, $189M volume",
    },
    {
        "slug": "what-price-will-ethereum-hit-in-2025",
        "category": "crypto",
        "x_keywords": ["ethereum price polymarket", "eth prediction market 2025"],
        "notes": "Ethereum price targets — 2982 comments, $76M volume",
    },
]

# ── Weather Series (CONTROL GROUP — zero insider-trading potential) ─────────────
# Weather contracts are daily events under a shared Series.
# Comments are at the Series level; price data is per daily event.
# The collector needs to:
#   1. Fetch comments from the Series ID
#   2. Fetch price history from individual daily event slugs
WEATHER_SERIES = [
    {
        "series_id": 10005,
        "series_slug": "nyc-daily-weather",
        "city": "new-york-city",
        "category": "weather",
        "comment_count": 4290,
        "notes": "NYC Daily Weather — zero information asymmetry, public NWS forecasts",
    },
    {
        "series_id": 10006,
        "series_slug": "london-daily-weather",
        "city": "london",
        "category": "weather",
        "comment_count": 8246,
        "notes": "London Daily Weather — highest comment count among weather series",
    },
]

# ── Output Paths ───────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
POLYMARKET_OUTPUT_DIR = f"{OUTPUT_DIR}/polymarket"
X_OUTPUT_DIR = f"{OUTPUT_DIR}/x"

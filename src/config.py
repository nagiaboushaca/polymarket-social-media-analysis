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
    # ── Elections / Politics ───────────────────────────────────────────────────
    {
        "slug": "presidential-election-winner-2024",
        "category": "politics",
        "x_keywords": ["polymarket trump", "trump prediction market", "trump election odds"],
        "notes": "Flagship 2024 election contract — enormous volume & X discourse",
    },
    # ── Federal Reserve / Economics ────────────────────────────────────────────
    {
        "slug": "fed-decision-in-october",
        "category": "economics",
        "x_keywords": ["polymarket fed", "fed rate cut prediction", "FOMC polymarket"],
        "notes": "Oct 2025 FOMC meeting — clean resolution, high trading volume",
    },
    # ── Placeholder slots — fill these in as you identify good contracts ───────
    # {
    #     "slug": "some-sports-event",
    #     "category": "sports",
    #     "x_keywords": ["polymarket superbowl", "superbowl odds"],
    #     "notes": "Clean baseline — low insider-trading concern",
    # },
    # {
    #     "slug": "some-geopolitical-event",
    #     "category": "geopolitics",
    #     "x_keywords": ["polymarket ukraine ceasefire"],
    #     "notes": "Potential genuine information asymmetry",
    # },
]

# ── Output Paths ───────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
POLYMARKET_OUTPUT_DIR = f"{OUTPUT_DIR}/polymarket"
X_OUTPUT_DIR = f"{OUTPUT_DIR}/x"

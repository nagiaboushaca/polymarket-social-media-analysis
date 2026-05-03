"""Discover weather temperature contracts on Polymarket by probing slug patterns."""
import requests
import time

GAMMA = "https://gamma-api.polymarket.com"

cities = [
    "london", "new-york", "los-angeles", "tokyo", "paris", "miami",
    "chicago", "sydney", "dubai", "delhi", "houston", "phoenix",
    "dallas", "denver", "atlanta", "san-francisco", "seattle",
    "washington-dc", "boston", "las-vegas",
]

dates = [
    "may-2-2026", "may-1-2026", "april-30-2026", "april-29-2026",
    "april-28-2026", "april-25-2026", "april-20-2026", "april-15-2026",
    "april-10-2026", "april-5-2026", "april-1-2026",
    "march-28-2026", "march-25-2026", "march-20-2026", "march-15-2026",
    "march-1-2026", "february-15-2026", "february-1-2026",
    "january-15-2026", "january-1-2026",
    "december-25-2025", "december-1-2025", "november-5-2025", "october-15-2025",
]

found = []
total_tried = 0

for city in cities:
    for date in dates:
        slug = f"highest-temperature-in-{city}-on-{date}"
        try:
            resp = requests.get(f"{GAMMA}/events", params={"slug": slug}, timeout=10)
            data = resp.json()
            if isinstance(data, list) and data:
                ev = data[0]
                found.append(slug)
                print(f"FOUND: {slug}  vol={ev.get('volume',0):>10,.0f}  comments={ev.get('commentCount',0):>4}  closed={ev.get('closed')}")
        except Exception as e:
            pass
        total_tried += 1
        if total_tried % 50 == 0:
            print(f"  ... tried {total_tried} slugs, found {len(found)} so far")
            time.sleep(0.3)

print(f"\n--- Total tried: {total_tried}, Total found: {len(found)} ---")
for s in found:
    print(f"  {s}")

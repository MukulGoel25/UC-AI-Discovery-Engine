from __future__ import annotations

import random

from engine import settings
from engine.collect.common import item, save_raw

CATS = {"cleaning": ["bathroom deep cleaning", "full home deep clean", "kitchen cleaning", "sofa cleaning"],
        "ac_appliance": ["AC service", "washing machine repair", "RO service", "fridge repair"],
        "salon_women": ["waxing and facial", "threading", "pedicure", "bridal makeup"],
        "plumbing": ["plumber for a leaking tap", "plumber for flush", "drain blockage"],
        "electrical": ["electrician for fan installation", "switchboard repair"],
        "pest_control": ["cockroach pest control", "termite treatment"]}
CITIES = ["Bangalore", "Gurgaon", "Noida", "Pune", "Mumbai", "Hyderabad", "Delhi", "Chennai"]
HH = ["my kids", "my parents", "my wife and I both work", "I live alone", "our landlord", "our society"]
GOOD = ["The professional was on time and very thorough.", "Excellent hygienic job, very professional.",
        "Great service, the didi was polite and quick.", "Work was done well, no complaints."]
BAD = ["He cancelled at the last minute.", "The bill was higher than shown, extra charges for parts.",
       "Refund still not processed, chat support is useless.", "Different person every time, quality is hit or miss."]
WHY_NOT = ["I took his personal number and now call him directly.", "Next time our society plumber did it for cheap.",
           "I forgot the AC needed service again before summer.", "I didn't know urban company also does pest control, used a local guy.",
           "Our maid handles the cleaning now.", "Honestly nothing else needed doing for months.",
           "Wanted the same beautician again but she was not available.", "It was a small job so the visit charge felt silly, did it myself.",
           "My wife books these things, not me.", "It was just a move-in clean, one time thing.", "Too expensive compared to the local wala."]
WHY_YES = ["I book every month now, it is routine.", "Been using for years, always book the same category.",
           "Will definitely book again, trust them at home.", "Second time booking, reminder came at the right time."]


def build(n: int = 4000):
    rnd = random.Random(7)
    out = []
    for i in range(n):
        cat = rnd.choice(list(CATS)); svc = rnd.choice(CATS[cat]); city = rnd.choice(CITIES)
        src = rnd.choices(["playstore", "reddit", "youtube", "appstore", "consumercomplaints_in"], [55, 18, 18, 5, 4])[0]
        ret = rnd.random() < 0.4
        good = rnd.random() < (0.75 if ret else 0.45)
        parts = [f"Booked {svc} in {city}" + (f" for {rnd.choice(HH)}." if rnd.random() < 0.5 else "."),
                 rnd.choice(GOOD if good else BAD), rnd.choice(WHY_YES if ret else WHY_NOT)]
        if rnd.random() < 0.3:
            parts.append(rnd.choice(["A friend suggested Urban Company.", "Saw an Instagram ad.", "Found it on Play Store."]))
        if not ret and rnd.random() < 0.6:
            parts.append(rnd.choice(["So I never booked again on the app.", "Haven't used the app since.", "Won't book again."]))
        text = " ".join(parts)
        rating = (rnd.choice([4, 5, 5]) if good else rnd.choice([1, 1, 2, 3])) if src in ("playstore", "appstore") else None
        fam = {"playstore": "app_review", "appstore": "app_review", "reddit": "forum", "youtube": "video"}.get(src, "complaint")
        out.append(item(src, fam, text, uid=f"demo{i}", rating=rating, date=f"2026-{rnd.randint(1, 10):02d}-{rnd.randint(1, 28):02d}",
                        url="https://example.com/demo", app="Urban Company" if fam == "app_review" else "", target="uc",
                        meta={"subreddit": city.lower()} if src == "reddit" else {}))
    for f in settings.RAW.glob("*.jsonl"):
        f.unlink()
    save_raw("demo", out)
    settings.write_json(settings.RAW / "_playstore_meta.json", {"Urban Company": {"id": "com.urbanclap.urbanclap", "target": "uc",
                        "histogram": [90000, 20000, 40000, 160000, 1460000], "reviews": 1772649, "ratings": 9000000}})
    settings.DEMO_FLAG.write_text("synthetic demo data", encoding="utf-8")
    print(f"  wrote {n} synthetic DEMO posts. Now run: python pipeline.py process")


def clear():
    if settings.DEMO_FLAG.exists():
        settings.DEMO_FLAG.unlink()
        for f in [settings.RAW / "demo.jsonl", settings.LLM_CODES, settings.SAMPLE_PLAN]:
            if f.exists():
                f.unlink()
        print("  removed DEMO data")

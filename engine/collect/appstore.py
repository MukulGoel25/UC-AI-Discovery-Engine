from __future__ import annotations

import time

from engine.collect.common import after_cutoff, get, item


def resolve(a: dict, country: str):
    if a.get("id"):
        return a["id"]
    r = get("https://itunes.apple.com/search", params={"term": a.get("query") or a["name"], "country": country,
                                                         "entity": "software", "limit": 3})
    try:
        res = r.json().get("results", []) if r is not None else []
    except ValueError:
        res = []
    return res[0]["trackId"] if res else None


def collect(cfg: dict) -> list[dict]:
    ac, country = cfg["appstore"], cfg.get("country", "in")
    out = []
    for a in ac["apps"]:
        app_id = resolve(a, country)
        if not app_id:
            print(f"  ! could not resolve {a['name']}")
            continue
        n = 0
        for sort in ac.get("sorts", ["mostrecent"]):
            for page in range(1, 11):
                url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby={sort}/json"
                r = get(url)
                if r is None or r.status_code != 200:
                    break
                try:
                    entries = r.json().get("feed", {}).get("entry", [])
                except ValueError:
                    break
                if isinstance(entries, dict):
                    entries = [entries]
                entries = [e for e in entries if "im:rating" in e]
                if not entries:
                    break
                for e in entries:
                    d = (e.get("updated", {}) or {}).get("label", "")[:10]
                    if not after_cutoff(d):
                        continue
                    out.append(item("appstore", "app_review", e.get("content", {}).get("label", ""),
                                    uid=e.get("id", {}).get("label", ""), title=e.get("title", {}).get("label", ""),
                                    rating=e.get("im:rating", {}).get("label"), date=d, app=a["name"],
                                    target=a["target"], url=f"https://apps.apple.com/{country}/app/id{app_id}"))
                    n += 1
                time.sleep(0.5)
        print(f"  {a['name']}: {n:,} reviews")
    return out

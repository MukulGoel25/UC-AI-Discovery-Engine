from __future__ import annotations

import time

from engine import settings
from engine.collect.common import after_cutoff, item, save_raw, to_iso


def resolve(app: dict, country: str) -> str | None:
    if app.get("id"):
        return app["id"]
    from google_play_scraper import search
    try:
        res = search(app.get("query") or app["name"], lang="en", country=country, n_hits=5)
    except Exception as e:
        print(f"  search failed for {app['name']}: {e}")
        return None
    name = app["name"].lower().split()[0]
    for r in res:
        if name in (r.get("title") or "").lower():
            return r.get("appId")
    return res[0].get("appId") if res else None


def _fetch(reviews, app_id, lang, country, sort, count, token):
    for attempt in range(3):
        try:
            return reviews(app_id, lang=lang, country=country, sort=sort, count=count, continuation_token=token)
        except Exception as e:
            print(f"    {app_id}/{lang}: {str(e)[:80]} - retry {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    return [], None


def collect(cfg: dict) -> list[dict]:
    from google_play_scraper import Sort, app as app_meta, reviews
    pc, country = cfg["playstore"], cfg.get("country", "in")
    meta_all = settings.read_json(settings.RAW / "_playstore_meta.json", {}) or {}
    have = {r["id"] for r in settings.read_jsonl(settings.RAW / "playstore.jsonl")}
    for a in pc["apps"]:
        app_id = resolve(a, country)
        if not app_id:
            print(f"  ! could not resolve {a['name']} - add its id in config/sources.yaml")
            continue
        try:
            m = app_meta(app_id, lang="en", country=country)
            meta_all[a["name"]] = {"id": app_id, "histogram": m.get("histogram"), "score": m.get("score"),
                                   "ratings": m.get("ratings"), "reviews": m.get("reviews"), "target": a["target"]}
            settings.write_json(settings.RAW / "_playstore_meta.json", meta_all)
        except Exception as e:
            print(f"  meta failed for {app_id}: {e}")
        sorts = pc.get("sorts", ["newest"])
        langs = pc.get("langs", ["en"])
        combos = [(lang, so) for lang in sorted(langs, key=lambda l: l == "en") for so in sorts]
        budget = a.get("max", 5000)
        for ci, (lang, so) in enumerate(combos):
            target = max(1, budget // (len(combos) - ci))
            sort = Sort.MOST_RELEVANT if so == "most_relevant" else Sort.NEWEST
            got, scanned, token, empty_pages, pages, batch = 0, 0, None, 0, 0, []
            t0 = time.time()
            while got < target:
                page, token = _fetch(reviews, app_id, lang, country, sort, 200, token)
                if not page:
                    break
                pages += 1
                scanned += len(page)
                in_range = 0
                for r in page:
                    d = to_iso(r.get("at"))
                    if not after_cutoff(d):
                        continue
                    in_range += 1
                    it = item("playstore", "app_review", r.get("content") or "", uid=r["reviewId"],
                              rating=r.get("score"), date=d, app=a["name"], target=a["target"],
                              url=f"https://play.google.com/store/apps/details?id={app_id}",
                              meta={"thumbs": r.get("thumbsUpCount"), "lang": lang, "sort": so,
                                    "replied": bool(r.get("replyContent")), "version": r.get("reviewCreatedVersion")})
                    if it["id"] not in have:
                        have.add(it["id"]); batch.append(it); got += 1
                if sort == Sort.NEWEST and in_range == 0:
                    break
                empty_pages = empty_pages + 1 if in_range == 0 else 0
                if empty_pages >= 5:
                    break
                if pages % 25 == 0:
                    print(f"    {a['name']} [{lang}/{so}] scanned {scanned:,}, kept {got:,} ({time.time() - t0:.0f}s)")
                if len(batch) >= 5000:
                    save_raw("playstore", batch); batch = []
                if token is None:
                    break
                time.sleep(0.3)
            if batch:
                save_raw("playstore", batch)
            budget -= got
            print(f"  {a['name']} [{lang}/{so}] kept {got:,} new of {scanned:,} scanned ({time.time() - t0:.0f}s)")
    return []
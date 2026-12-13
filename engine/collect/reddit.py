from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from engine.collect.common import after_cutoff, get, item, to_iso


_warned = set()


def _windows(after: str, days: int = 120):
    end = datetime.now(timezone.utc)
    start = datetime.fromisoformat(after).replace(tzinfo=timezone.utc)
    while end > start:
        s = max(start, end - timedelta(days=days))
        yield int(s.timestamp()), int(end.timestamp())
        end = s


def _page(base, kind, params, cap):
    params = dict(params)
    after = params.pop("after", "2024-01-01")
    got = []
    for w_after, w_before in _windows(after):
        before = w_before
        while len(got) < cap:
            p = dict(params, limit=100, sort="desc", after=w_after, before=before)
            r = get(f"{base}/api/{kind}/search", params=p, timeout=90)
            if r is None or r.status_code != 200:
                key = (kind, getattr(r, "status_code", None))
                if key not in _warned:
                    _warned.add(key)
                    print(f"   ! Arctic Shift {kind} HTTP {getattr(r, 'status_code', 'none')}: {(r.text if r is not None else '')[:200]}")
                break
            try:
                data = r.json().get("data") or []
            except ValueError:
                break
            if not data:
                break
            got.extend(data)
            before = int(data[-1]["created_utc"])
            if len(data) < 100:
                break
            time.sleep(0.6)
        if len(got) >= cap:
            break
    return got[:cap]


def collect(cfg: dict) -> list[dict]:
    rc = cfg["reddit"]
    base, after = rc["base_url"].rstrip("/"), cfg.get("date_from") or "2024-01-01"
    out, posts_seen = [], {}
    for sub, city in rc["subreddits"].items():
        n_sub = 0
        for q in rc["queries"]:
            posts = _page(base, "posts", {"subreddit": sub, "query": q, "after": after}, rc.get("max_per_query", 1500))
            for p in posts:
                if p["id"] in posts_seen:
                    continue
                posts_seen[p["id"]] = (sub, city, p.get("num_comments", 0), p.get("title", ""))
                d = to_iso(p.get("created_utc"))
                if not after_cutoff(d):
                    continue
                out.append(item("reddit", "forum", p.get("selftext") or "", uid=p["id"], title=p.get("title", ""), date=d,
                                url=f"https://www.reddit.com{p.get('permalink', '')}",
                                meta={"subreddit": sub, "city_hint": city, "kind": "post", "score": p.get("score"), "query": q}))
                n_sub += 1
            for c in _page(base, "comments", {"subreddit": sub, "body": q, "after": after}, 400):
                d = to_iso(c.get("created_utc"))
                out.append(item("reddit", "forum", c.get("body", ""), uid=c["id"], date=d,
                                url=f"https://www.reddit.com/r/{sub}/comments/{str(c.get('link_id', ''))[3:]}/_/{c['id']}",
                                meta={"subreddit": sub, "city_hint": city, "kind": "comment", "score": c.get("score"), "query": q}))
                n_sub += 1
        print(f"  r/{sub}: {n_sub:,} items")
    cap = rc.get("comments_per_post", 150)
    todo = [(pid, v) for pid, v in posts_seen.items() if (v[2] or 0) > 0]
    print(f"  fetching comment threads for {len(todo):,} posts ...")
    for i, (pid, (sub, city, _, title)) in enumerate(todo):
        r = get(f"{base}/api/comments/search", params={"link_id": pid, "limit": min(100, cap)}, timeout=60)
        if r is None or r.status_code != 200:
            continue
        try:
            data = r.json().get("data") or []
        except ValueError:
            continue
        for c in data:
            out.append(item("reddit", "forum", c.get("body", ""), uid=c["id"], date=to_iso(c.get("created_utc")),
                            url=f"https://www.reddit.com/r/{sub}/comments/{pid}/_/{c['id']}",
                            meta={"subreddit": sub, "city_hint": city, "kind": "comment", "thread": title[:140],
                                  "score": c.get("score")}))
        if i % 200 == 0 and i:
            print(f"   {i:,}/{len(todo):,} threads")
        time.sleep(0.4)
    return out

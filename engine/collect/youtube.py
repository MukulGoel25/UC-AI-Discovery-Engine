from __future__ import annotations

import re

from engine import settings
from engine.collect.common import after_cutoff, get, item, save_raw

API = "https://www.googleapis.com/youtube/v3/"
STATE = settings.RAW / "_youtube_state.json"


def _known_videos() -> set[str]:
    vids = set()
    for r in settings.read_jsonl(settings.RAW / "youtube.jsonl"):
        m = re.search(r"v=([\w-]{6,})", r.get("url", ""))
        if m:
            vids.add(m.group(1))
    return vids


def collect(cfg: dict) -> list[dict]:
    yc = cfg["youtube"]
    key = settings.env("YOUTUBE_API_KEY").strip()
    if not key:
        print("  ! YOUTUBE_API_KEY missing in .env - skipping")
        return []
    state = settings.read_json(STATE, {}) or {}
    done_q = set(state.get("done_queries", []))
    seen = _known_videos()
    per_q = min(50, int(yc.get("videos_per_query", 50)))
    order = yc.get("order", "relevance")
    units, budget, total = 0, yc.get("quota_budget", 9000), 0
    after = (cfg.get("date_from") or "2024-01-01") + "T00:00:00Z"
    print(f"  {len(seen):,} videos already collected will be skipped; {len(done_q)} queries already done")
    quota_hit = False
    for q in yc["queries"]:
        qkey = f"{q}|{per_q}|{order}|{after[:10]}"
        if qkey in done_q:
            continue
        if units + 100 > budget:
            print("  quota budget for this run reached - rerun tomorrow to continue"); break
        r = get(API + "search", params={"part": "snippet", "q": q, "type": "video", "regionCode": "IN",
                                        "maxResults": per_q, "publishedAfter": after, "order": order, "key": key})
        units += 100
        if r is None or r.status_code != 200:
            msg = r.text[:200] if r is not None else "no response"
            print(f"  search failed '{q}': {getattr(r, 'status_code', '')} {msg}")
            if r is not None and r.status_code == 403:
                quota_hit = True
                break
            continue
        vids = [(v["id"]["videoId"], v["snippet"]["title"]) for v in r.json().get("items", []) if v["id"].get("videoId")]
        new_vids = [(v, t) for v, t in vids if v not in seen]
        out, finished = [], True
        for vid, vtitle in new_vids:
            seen.add(vid)
            token, got = None, 0
            while got < yc.get("max_comments_per_video", 1500):
                if units >= budget:
                    finished = False
                    break
                p = {"part": "snippet,replies" if yc.get("include_replies", True) else "snippet", "videoId": vid,
                     "maxResults": 100, "order": "relevance", "textFormat": "plainText", "key": key}
                if token:
                    p["pageToken"] = token
                c = get(API + "commentThreads", params=p)
                units += 1
                if c is None or c.status_code != 200:
                    if c is not None and c.status_code == 403 and "quota" in c.text.lower():
                        quota_hit, finished = True, False
                    break
                js = c.json()
                for th in js.get("items", []):
                    tops = [th["snippet"]["topLevelComment"]] + (th.get("replies", {}) or {}).get("comments", [])
                    for cm in tops:
                        s = cm["snippet"]
                        d = s.get("publishedAt", "")[:10]
                        if not after_cutoff(d):
                            continue
                        out.append(item("youtube", "video", s.get("textOriginal") or s.get("textDisplay", ""),
                                        uid=cm["id"], date=d, url=f"https://www.youtube.com/watch?v={vid}",
                                        meta={"video": vtitle, "query": q, "likes": s.get("likeCount")}))
                        got += 1
                token = js.get("nextPageToken")
                if not token:
                    break
            if quota_hit or not finished:
                break
        if out:
            save_raw("youtube", out)
        total += len(out)
        print(f"  '{q}': {len(vids)} videos ({len(new_vids)} new), {len(out):,} comments (units used {units:,})")
        if finished and not quota_hit:
            done_q.add(qkey)
            settings.write_json(STATE, {"done_queries": sorted(done_q)})
        if quota_hit:
            print("  YouTube daily quota exhausted - rerun after ~1:30 PM IST tomorrow; finished queries are skipped")
            break
    print(f"  youtube this run: +{total:,} comments")
    return []
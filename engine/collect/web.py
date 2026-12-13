from __future__ import annotations

import re
import time
from collections import deque
from urllib import robotparser
from urllib.parse import urljoin, urlparse

from engine.collect.common import get, item

_robots: dict[str, robotparser.RobotFileParser] = {}


def allowed(url: str, ua: str) -> bool:
    host = urlparse(url).scheme + "://" + urlparse(url).netloc
    if host not in _robots:
        rp = robotparser.RobotFileParser()
        r = get(host + "/robots.txt", headers={"User-Agent": ua}, tries=2)
        rp.parse(r.text.splitlines() if (r is not None and r.status_code == 200) else [])
        _robots[host] = rp
    return _robots[host].can_fetch(ua, url)


def _links(html: str, base: str) -> list[str]:
    return [urljoin(base, h).split("#")[0] for h in re.findall(r'href=["\']([^"\']+)["\']', html)]


def _extract(html: str, url: str) -> tuple[str, str, str | None]:
    import trafilatura
    text = trafilatura.extract(html, url=url, include_comments=True, include_tables=False) or ""
    md = trafilatura.extract_metadata(html)
    title = (md.title if md else "") or ""
    date = (md.date if md else None)
    return title, text, date


def collect(cfg: dict) -> list[dict]:
    wc = cfg["web"]
    ua, delay, out = wc.get("user_agent", "research-bot"), wc.get("delay_seconds", 2), []
    for site in wc["sites"]:
        if site.get("enabled", True) is False or not site.get("start_urls"):
            print(f"  {site['name']}: disabled")
            continue
        item_re = re.compile(site["item_pattern"]) if site.get("item_pattern") else None
        follow_re = re.compile(site["follow_pattern"]) if site.get("follow_pattern") else None
        q, seen, items, pages, blocked = deque(site["start_urls"]), set(), set(), 0, 0
        while q and pages < site.get("max_pages", 20):
            url = q.popleft()
            if url in seen:
                continue
            seen.add(url)
            if not allowed(url, ua):
                blocked += 1
                continue
            r = get(url, headers={"User-Agent": ua})
            time.sleep(delay)
            pages += 1
            if r is None or r.status_code != 200:
                continue
            for l in _links(r.text, url):
                if item_re and item_re.search(l):
                    items.add(l)
                elif follow_re and follow_re.search(l) and l not in seen:
                    q.append(l)
        items = list(items)[: site.get("max_items", 500)]
        n = 0
        for url in items:
            if not allowed(url, ua):
                blocked += 1
                continue
            r = get(url, headers={"User-Agent": ua})
            time.sleep(delay)
            if r is None or r.status_code != 200:
                continue
            title, text, date = _extract(r.text, url)
            if len(text) < 40:
                continue
            out.append(item(site["name"], site.get("family", "complaint"), text[:6000], uid=url, title=title,
                            date=date, url=url, target="uc"))
            n += 1
        print(f"  {site['name']}: {pages} listing pages, {len(items)} item links, {n} saved, {blocked} blocked by robots.txt")
    return out

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone

import requests

from engine import settings

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"


def item(source: str, family: str, text: str, *, uid: str, title: str = "", rating=None, date=None,
         url: str = "", app: str = "", target: str = "general", meta: dict | None = None) -> dict:
    return {
        "id": source[:3] + "_" + hashlib.md5(f"{source}|{uid}".encode()).hexdigest()[:14],
        "source": source, "family": family, "app": app, "target": target,
        "title": (title or "").strip(), "text": (text or "").strip(),
        "rating": int(rating) if rating not in (None, "") else None,
        "date": to_iso(date), "url": url, "meta": meta or {},
    }


def to_iso(d) -> str | None:
    if d is None or d == "":
        return None
    if isinstance(d, (int, float)):
        return datetime.fromtimestamp(d, tz=timezone.utc).date().isoformat()
    if isinstance(d, datetime):
        return d.date().isoformat()
    s = str(d)
    return s[:10] if len(s) >= 10 else s


def after_cutoff(date_iso: str | None) -> bool:
    cut = settings.sources_cfg().get("date_from")
    return not (cut and date_iso and date_iso < cut)


def save_raw(name: str, items: list[dict]) -> None:
    path = settings.RAW / f"{name}.jsonl"
    old = {r["id"]: r for r in settings.read_jsonl(path)}
    before = len(old)
    for it in items:
        if it.get("text") or it.get("title"):
            old[it["id"]] = it
    settings.write_jsonl(path, old.values())
    print(f"  saved {len(old):,} items to data/raw/{name}.jsonl (+{len(old) - before:,} new)")


def get(url: str, params=None, headers=None, tries: int = 5, timeout: int = 40, **kw):
    h = {"User-Agent": UA}
    h.update(headers or {})
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 5 * (i + 1)))
                time.sleep(min(wait, 60))
                continue
            return r
        except requests.RequestException:
            time.sleep(3 * (i + 1))
    return None

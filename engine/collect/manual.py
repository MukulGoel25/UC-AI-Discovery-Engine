from __future__ import annotations

import pandas as pd

from engine import settings
from engine.collect.common import item


def collect(cfg: dict) -> list[dict]:
    out = []
    for f in sorted(settings.MANUAL.glob("*.csv")):
        df = pd.read_csv(f).fillna("")
        if "text" not in df.columns:
            print(f"  ! {f.name} has no 'text' column"); continue
        src = f.stem.lower()
        for i, r in df.iterrows():
            fam = str(r.get("family") or ("complaint" if "trustpilot" in src else "manual"))
            out.append(item(str(r.get("source") or src), fam, str(r["text"]), uid=f"{f.name}#{i}",
                            title=str(r.get("title", "")), rating=r.get("rating") or None, date=r.get("date") or None,
                            url=str(r.get("url", "")), target=str(r.get("target") or "uc")))
        print(f"  {f.name}: {len(df)} rows")
    for f in sorted(settings.MANUAL.glob("*.txt")):
        chunks = [c.strip() for c in f.read_text(encoding="utf-8").split("\n\n") if c.strip()]
        for i, c in enumerate(chunks):
            out.append(item(f.stem.lower(), "manual", c, uid=f"{f.name}#{i}"))
        print(f"  {f.name}: {len(chunks)} posts")
    return out

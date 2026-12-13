from __future__ import annotations

import shutil

import pandas as pd

from engine import settings

COLS = ["id", "source", "family", "app", "target", "title", "full", "rating", "date", "url", "lang", "subreddit", "city",
        "category_final", "household_final", "acq_final", "alternatives", "expectations", "triggers", "repeat_status",
        "primary_theme", "primary_theme_src", "primary_theme_conf", "next_need_handler", "need_trigger",
        "nothing_went_wrong", "relevant", "mentions_uc", "in_scope", "llm_reason_quote", "llm_unmet_need",
        "llm_post_service_expectation", "w_rating", "coded_llm", "words"]


def run():
    df = pd.read_parquet(settings.POSTS_CODED)
    cols = [c for c in COLS if c in df.columns]
    d = df[df["in_scope"] | (df["family"] == "company")][cols].copy()
    d["full"] = d["full"].str.slice(0, 900)
    p = settings.DEPLOY / "posts.parquet"
    d.to_parquet(p, index=False, compression="zstd")
    for f in (settings.INSIGHTS_FILE, settings.CLUSTERS_FILE, settings.OUT / "clean_stats.json", settings.USAGE_FILE,
              settings.EVALS / "report.json", settings.EVALS / "report_history.json", settings.EVALS / "propagation.json",
              settings.RAW / "_playstore_meta.json"):
        if f.exists():
            shutil.copy(f, settings.DEPLOY / f.name)
    if settings.is_demo():
        (settings.DEPLOY / "DEMO").write_text("demo", encoding="utf-8")
    elif (settings.DEPLOY / "DEMO").exists():
        (settings.DEPLOY / "DEMO").unlink()
    mb = p.stat().st_size / 1e6
    print(f"  data/deploy/posts.parquet: {len(d):,} rows, {mb:.1f} MB" + ("  (!) over GitHub's 100 MB limit" if mb > 95 else ""))
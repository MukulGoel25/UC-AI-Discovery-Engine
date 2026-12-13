from __future__ import annotations

import argparse
import importlib
import sys
import time

from engine import settings

COLLECTORS = ["playstore", "appstore", "youtube", "reddit", "web", "investor", "manual"]


def cmd_collect(only: str | None):
    from engine.collect.common import save_raw
    from engine import demo
    demo.clear()
    cfg = settings.sources_cfg()
    for name in (only.split(",") if only else COLLECTORS):
        if not cfg.get(name, {}).get("enabled", True):
            print(f"\n== {name}: disabled in config"); continue
        print(f"\n== {name}")
        t = time.time()
        try:
            items = importlib.import_module(f"engine.collect.{name}").collect(cfg)
        except KeyboardInterrupt:
            print("  interrupted"); break
        except Exception as e:
            print(f"  ! {name} failed: {e}"); continue
        if items:
            save_raw(name, items)
        print(f"  ({time.time() - t:.0f}s)")
    status()


def status():
    import pandas as pd
    total = 0
    print("\nRaw volume")
    for f in sorted(settings.RAW.glob("*.jsonl")):
        n = sum(1 for _ in f.open(encoding="utf-8"))
        total += n
        print(f"  {f.stem:24s} {n:>9,}")
    print(f"  {'TOTAL':24s} {total:>9,}   (target >= 150,000)")
    if settings.POSTS_CODED.exists():
        d = pd.read_parquet(settings.POSTS_CODED, columns=["relevant", "coded_llm"])
        print(f"  coded: {int(d['coded_llm'].sum()):,} by LLM, {int(d['relevant'].sum()):,} relevant customer posts")
    if settings.is_demo():
        print("  (DEMO data)")


def probe():
    cfg = settings.sources_cfg()
    from engine.collect.common import get
    rows = []

    def ok(name, good, note):
        rows.append((name, "OK " if good else "FAIL", note))
        print(f"  {'OK  ' if good else 'FAIL'} {name:12s} {note}")

    print("Probing sources (tiny requests only)...")
    try:
        from google_play_scraper import app, reviews
        m = app("com.urbanclap.urbanclap", lang="en", country="in")
        r, _ = reviews("com.urbanclap.urbanclap", lang="en", country="in", count=3)
        ok("playstore", bool(r), f"UC has {m.get('reviews'):,} reviews on store; sample fetch OK")
    except Exception as e:
        ok("playstore", False, str(e)[:120])
    r = get("https://itunes.apple.com/in/rss/customerreviews/page=1/id=1032480595/sortby=mostrecent/json")
    ok("appstore", r is not None and r.status_code == 200, f"HTTP {getattr(r, 'status_code', 'none')}")
    key = settings.env("YOUTUBE_API_KEY").strip()
    if not (settings.ROOT / ".env").exists():
        print(f"  ! no .env file in {settings.ROOT}")
    if key:
        r = get("https://www.googleapis.com/youtube/v3/i18nRegions", params={"part": "snippet", "key": key})
        ok("youtube", r is not None and r.status_code == 200, f"HTTP {getattr(r, 'status_code', 'none')} (1 quota unit)")
    else:
        ok("youtube", False, "YOUTUBE_API_KEY missing in .env")
    base = cfg["reddit"]["base_url"]
    import time as _t
    now = int(_t.time())
    r = get(f"{base}/api/posts/search", params={"subreddit": "bangalore", "query": "urban company", "limit": 5,
                                                "after": now - 120 * 86400, "before": now})
    n = len((r.json() or {}).get("data") or []) if (r is not None and r.status_code == 200) else 0
    ok("reddit", n > 0, f"Arctic Shift HTTP {getattr(r, 'status_code', 'none')}, {n} sample posts"
       + ("" if n else f" - {(r.text if r is not None else '')[:160]}"))
    from engine.collect.web import allowed
    for site in cfg["web"]["sites"]:
        if site.get("enabled", True) is False or not site.get("start_urls"):
            ok(site["name"], True, "disabled by config"); continue
        u = site["start_urls"][0]
        a = allowed(u, cfg["web"]["user_agent"])
        r = get(u, headers={"User-Agent": cfg["web"]["user_agent"]}) if a else None
        ok(site["name"], a and r is not None and r.status_code == 200,
           "blocked by robots.txt" if not a else f"HTTP {getattr(r, 'status_code', 'none')}")
    u = cfg["investor"]["urls"][0]
    r = get(u, headers={"Referer": "https://www.nseindia.com/"})
    good = r is not None and r.status_code == 200 and r.content[:4] == b"%PDF"
    ok("investor", good, "PDF reachable" if good else "blocked -> save PDFs manually into data/manual/investor/")
    from engine import llm
    if llm.available():
        try:
            out = llm.complete_json('Return JSON {"ok": true}', max_tokens=50)
            ok("llm", bool(out), f"{llm.provider()} / {llm.model_name()}")
        except Exception as e:
            ok("llm", False, str(e)[:140])
    else:
        ok("llm", False, "no GEMINI_API_KEY / GROQ_API_KEY -> rule coder only")
    try:
        import sentence_transformers
        ok("embeddings", True, "sentence-transformers installed")
    except ImportError:
        ok("embeddings", False, "not installed -> TF-IDF fallback (pip install -r requirements-embed.txt)")


def main(argv=None):
    p = argparse.ArgumentParser(description="Urban Company discovery engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    c = sub.add_parser("collect"); c.add_argument("--only")
    sub.add_parser("clean")
    e = sub.add_parser("embed"); e.add_argument("--force", action="store_true")
    x = sub.add_parser("extract"); x.add_argument("--limit", type=int); x.add_argument("--budget", type=int); x.add_argument("--resample", action="store_true")
    sub.add_parser("propagate")
    t = sub.add_parser("themes"); t.add_argument("--k", type=int)
    sub.add_parser("insights")
    pr = sub.add_parser("process"); pr.add_argument("--limit", type=int)
    g = sub.add_parser("golden-sample"); g.add_argument("--n", type=int, default=20)
    v = sub.add_parser("eval"); v.add_argument("--fresh", action="store_true"); v.add_argument("--tag", default="latest")
    ta = sub.add_parser("theme-audit"); ta.add_argument("--per-theme", type=int, default=8)
    sub.add_parser("export"); sub.add_parser("status"); sub.add_parser("demo"); sub.add_parser("demo-clear")
    a = p.parse_args(argv)

    if a.cmd == "probe":
        return probe()
    if a.cmd == "collect":
        return cmd_collect(a.only)
    if a.cmd == "status":
        return status()
    if a.cmd == "demo":
        from engine import demo; return demo.build()
    if a.cmd == "demo-clear":
        from engine import demo; return demo.clear()
    steps = {"clean": ["clean"], "embed": ["embed"], "extract": ["extract"], "propagate": ["propagate"], "themes": ["themes"],
             "insights": ["insights"], "export": ["export"],
             "process": ["clean", "embed", "extract", "propagate", "themes", "insights", "export"]}.get(a.cmd)
    if steps:
        for s in steps:
            print(f"\n== {s}")
            t0 = time.time()
            mod = importlib.import_module(f"engine.{s}")
            if s == "embed":
                mod.run(force=getattr(a, "force", False))
            elif s == "extract":
                mod.run(limit=getattr(a, "limit", None), resample=getattr(a, "resample", False), budget=getattr(a, "budget", None))
            elif s == "themes":
                mod.run(k=getattr(a, "k", None))
            else:
                mod.run()
            print(f"  ({time.time() - t0:.0f}s)")
        if a.cmd == "process":
            print("\nDone. Run:  streamlit run app.py")
        return
    from engine import evals
    if a.cmd == "golden-sample":
        evals.golden_sample(a.n); evals.corrections_template()
    elif a.cmd == "eval":
        evals.run(fresh=a.fresh, tag=a.tag)
    elif a.cmd == "theme-audit":
        evals.theme_audit(a.per_theme)


if __name__ == "__main__":
    sys.exit(main())

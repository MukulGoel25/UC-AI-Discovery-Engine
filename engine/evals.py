from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from engine import llm, settings
from engine.extract import ENUMS, code_batch
from engine.mlkit import cohen_kappa

FIELDS = ["relevant", "repeat_status", "primary_theme", "next_need_handler", "need_trigger", "nothing_went_wrong"]
GOLD = settings.EVALS / "golden_set.csv"


def golden_sample(n: int = 20):
    df = pd.read_parquet(settings.POSTS_CODED)
    d = df[df["in_scope"] & ~df["low_info"] & (df["family"] != "company") & (df["words"] >= 8)]
    picks = []
    per = max(1, n // max(1, d["family"].nunique()))
    for fam, g in d.groupby("family"):
        rel = g[g["relevant"]]
        picks.append(rel[rel["repeat_status"].isin(["did_not_return", "will_not_return"])].sample(min(2, len(rel)), random_state=1)
                     if len(rel) else g.head(0))
        picks.append(g.sample(min(per, len(g)), random_state=2))
    G = pd.concat(picks).drop_duplicates("id").head(n)
    if len(G) < n:
        G = pd.concat([G, d[~d["id"].isin(G["id"])].sample(n - len(G), random_state=3)])
    out = G[["id", "source", "rating", "full", "url"]].rename(columns={"full": "text"})
    for f in FIELDS:
        out["gold_" + f] = ""
    out["notes"] = ""
    out.to_csv(GOLD, index=False, encoding="utf-8-sig")
    tx = settings.taxonomy()
    book = ["# Golden-set codebook (label by hand, BEFORE looking at model output)", "",
            "relevant: TRUE / FALSE", f"repeat_status: {' | '.join(ENUMS['repeat_status'])}",
            f"need_trigger: {' | '.join(ENUMS['need_trigger'])}", f"next_need_handler: {' | '.join(ENUMS['next_need_handler'])}",
            "nothing_went_wrong: TRUE / FALSE / blank (not applicable)", "", "primary_theme:"] + \
           [f"- {k}: {v['label']} - {v['desc']}" for k, v in tx["themes"].items()]
    (settings.EVALS / "golden_codebook.md").write_text("\n".join(book), encoding="utf-8")
    print(f"  wrote {len(out)} posts to evals/golden_set.csv - fill the gold_* columns by hand, then run: python pipeline.py eval")


def _norm(v):
    s = str(v).strip().lower()
    if s in ("", "nan", "none", "null"):
        return ""
    if s in ("true", "1", "yes", "y"):
        return "true"
    if s in ("false", "0", "no", "n"):
        return "false"
    return s.split("_")[0] if s.startswith("t") and s[1:3].isdigit() else s


def run(fresh: bool = False, tag: str = "latest"):
    if not GOLD.exists():
        raise SystemExit("Run: python pipeline.py golden-sample  (then hand-label it)")
    G = pd.read_csv(GOLD).fillna("")
    if not (G[[f"gold_{f}" for f in FIELDS]].astype(str) != "").any(axis=1).any():
        raise SystemExit("evals/golden_set.csv has no gold labels yet - label it by hand first.")
    codes = {r["id"]: r for r in settings.read_jsonl(settings.LLM_CODES)}
    need = [r for r in G.to_dict("records") if fresh or r["id"] not in codes]
    if need:
        if not llm.available():
            raise SystemExit("Some golden posts are not LLM-coded and no LLM key is set.")
        rows = [{"id": r["id"], "source": r["source"], "rating": r["rating"], "full": r["text"]} for r in need]
        for i in range(0, len(rows), 10):
            for c in code_batch(rows[i:i + 10]):
                codes[c["id"]] = c
    rep = {"tag": tag, "when": datetime.now().isoformat(timespec="minutes"), "model": llm.model_name(), "n": len(G), "fields": {}, "failures": []}
    for f in FIELDS:
        gold, pred, ids = [], [], []
        for r in G.to_dict("records"):
            g = _norm(r.get("gold_" + f, ""))
            if g == "" and f != "nothing_went_wrong":
                continue
            p = _norm(codes.get(r["id"], {}).get(f, ""))
            gold.append(g); pred.append(p); ids.append(r["id"])
        if not gold:
            continue
        agree = sum(a == b for a, b in zip(gold, pred)) / len(gold)
        kappa = cohen_kappa(gold, pred)
        rep["fields"][f] = {"n": len(gold), "agreement": round(agree, 3), "kappa": None if kappa is None or kappa != kappa else round(float(kappa), 3)}
        for i, a, b in zip(ids, gold, pred):
            if a != b:
                txt = G.loc[G["id"] == i, "text"].iloc[0]
                rep["failures"].append({"id": i, "field": f, "gold": a, "model": b, "text": str(txt)[:240]})
    hist = settings.read_json(settings.EVALS / "report_history.json", []) or []
    hist.append({k: rep[k] for k in ("tag", "when", "model", "n", "fields")})
    settings.write_json(settings.EVALS / "report_history.json", hist)
    settings.write_json(settings.EVALS / "report.json", rep)
    md = [f"# Golden-set evaluation ({tag}, {rep['when']}, model {rep['model']})", "", "| field | n | agreement | kappa |", "|---|---|---|---|"]
    md += [f"| {f} | {v['n']} | {v['agreement']:.0%} | {v['kappa']} |" for f, v in rep["fields"].items()]
    md += ["", "## Where the engine disagreed with me", ""]
    md += [f"- **{x['field']}** gold `{x['gold']}` vs model `{x['model']}`: {x['text']}" for x in rep["failures"]]
    (settings.EVALS / "report.md").write_text("\n".join(md), encoding="utf-8")
    for f, v in rep["fields"].items():
        print(f"  {f:20s} agreement {v['agreement']:.0%}  kappa {v['kappa']}")
    print("  -> evals/report.md (paste into the AI Evidence Log)")


def theme_audit(per_theme: int = 8):
    df = pd.read_parquet(settings.POSTS_CODED)
    d = df[(df["primary_theme_src"] == "model") & df["relevant"]]
    out = d.groupby("primary_theme", group_keys=False).apply(lambda g: g.sample(min(per_theme, len(g)), random_state=5))
    out = out[["id", "primary_theme", "primary_theme_conf", "full", "url"]].rename(columns={"full": "text"})
    out["correct (y/n)"] = ""
    out.to_csv(settings.EVALS / "theme_audit.csv", index=False, encoding="utf-8-sig")
    print(f"  wrote {len(out)} model-labelled posts to evals/theme_audit.csv for spot-checking propagation")


def corrections_template():
    p = settings.EVALS / "corrections.md"
    if not p.exists():
        p.write_text("""# Where I rejected or corrected AI output

## 1. <short title>
- What the AI said:
- Evidence that it was wrong (post ids / counts):
- What I changed (prompt, taxonomy, rule, or conclusion):
- Effect (before -> after agreement or finding):

## 2. <short title>

## 3. <short title>
""", encoding="utf-8")
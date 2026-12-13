from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

from engine import llm, settings

RET = {"returned", "will_return"}
NON = {"did_not_return", "will_not_return"}


def wshare(df: pd.DataFrame, col: str, mask=None, w: str = "w_rating", top: int = 12, explode: bool = False,
           drop=("", "uncertain", "none_mentioned", "unclear", "unknown", "nan")) -> list[dict]:
    d = df if mask is None else df[mask]
    if d.empty:
        return []
    s = d[col].fillna("").astype(str)
    ww = d[w].astype(float) if w in d else pd.Series(1.0, index=d.index)
    if explode:
        tmp = pd.DataFrame({"v": s.str.split("|"), "w": ww}).explode("v")
    else:
        tmp = pd.DataFrame({"v": s, "w": ww})
    tmp = tmp[~tmp["v"].isin(drop)]
    if tmp.empty:
        return []
    tot_w, tot_n = tmp["w"].sum(), len(tmp)
    g = tmp.groupby("v").agg(n=("w", "size"), w=("w", "sum")).sort_values("w", ascending=False).head(top)
    out = []
    for v, r in g.iterrows():
        out.append({"value": v, "n": int(r["n"]), "share_raw": round(r["n"] / tot_n, 4),
                    "share_adj": round(r["w"] / tot_w, 4) if tot_w else 0.0})
    return out


def wilson(p: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0, c - h), 4), round(min(1, c + h), 4))


def prop(df: pd.DataFrame, cond: pd.Series, w: str = "w_rating") -> dict:
    if df.empty:
        return {"n": 0, "p_raw": 0, "p_adj": 0, "ci": [0, 0]}
    ww = df[w].astype(float)
    x = cond.loc[df.index].astype(float)
    p_adj = float((ww * x).sum() / ww.sum()) if ww.sum() else 0.0
    n_eff = (ww.sum() ** 2) / (ww.pow(2).sum()) if ww.pow(2).sum() else 0
    return {"n": int(len(df)), "hits": int(x.sum()), "p_raw": round(float(x.mean()), 4), "p_adj": round(p_adj, 4),
            "ci": list(wilson(p_adj, n_eff))}


def quotes(df: pd.DataFrame, mask, k: int = 8, by: str | None = "primary_theme") -> list[dict]:
    d = df[mask].copy()
    if d.empty:
        return []
    d["q"] = np.where(d.get("llm_reason_quote", "").astype(str).str.len() > 8, d.get("llm_reason_quote", ""),
                      d["full"].str.slice(0, 240))
    d["score"] = d["coded_llm"].astype(int) * 2 + (d["words"].clip(0, 80) / 80) + d["primary_theme_conf"]
    d = d.sort_values("score", ascending=False)
    picked, seen_src, seen_by = [], {}, {}
    for _, r in d.iterrows():
        if len(picked) >= k:
            break
        key = r[by] if by else None
        if seen_src.get(r["source"], 0) >= max(2, k // 3) or (by and seen_by.get(key, 0) >= 2):
            continue
        seen_src[r["source"]] = seen_src.get(r["source"], 0) + 1
        if by:
            seen_by[key] = seen_by.get(key, 0) + 1
        picked.append({"id": r["id"], "quote": str(r["q"])[:260], "source": r["source"], "app": r.get("app", ""),
                       "rating": None if pd.isna(r["rating"]) else int(r["rating"]), "category": r["category_final"],
                       "city": r["city"], "theme": r["primary_theme"], "repeat": r["repeat_status"], "url": r["url"]})
    return picked


def crosstab(df: pd.DataFrame, row: str, col: str = "primary_theme", top_rows: int = 8, top_cols: int = 10,
             w: str = "w_rating", explode_row: bool = False) -> dict:
    d = df[[row, col, w]].copy()
    d[row] = d[row].fillna("").astype(str)
    if explode_row:
        d[row] = d[row].str.split("|")
        d = d.explode(row)
    d = d[~d[row].isin(["", "unknown", "nan", "uncertain"]) & ~d[col].isin(["", "uncertain", "T99_other"])]
    if d.empty:
        return {"rows": [], "cols": [], "values": [], "n": []}
    rows = d.groupby(row)[w].sum().sort_values(ascending=False).head(top_rows).index.tolist()
    cols = d.groupby(col)[w].sum().sort_values(ascending=False).head(top_cols).index.tolist()
    vals, ns = [], []
    for r in rows:
        sub = d[d[row] == r]
        tot = sub[w].sum()
        vals.append([round(float(sub.loc[sub[col] == c, w].sum() / tot), 4) if tot else 0 for c in cols])
        ns.append(int(len(sub)))
    return {"rows": rows, "cols": cols, "values": vals, "n": ns}


NARR_SYS = """You are a senior product researcher at Urban Company's Consumer Growth team. Goal metric: % of customers who
complete another booking within 90 days of a completed booking. Solutions cannot use discounts, pricing, memberships or
changes to professional pay/management; they must work from the customer's side.
Write findings ONLY from the evidence provided. Every bullet must end with citations in square brackets using either
post ids from the quotes (e.g. [pla_ab12cd34ef56gh]) or stat keys from the stats (e.g. [stat:handler]). Be specific, use
numbers (adjusted %), and say what it implies for repeat bookings. No generic advice."""


def narrate(qid: str, question: str, stats: dict, qs: list[dict]) -> dict:
    valid_ids = {q["id"] for q in qs}
    valid_stats = set(stats.keys())
    if not llm.available():
        return {"bullets": _template(stats), "grounded": 1.0, "by": "template"}
    prompt = (f"Question {qid}: {question}\n\nSTATS (shares are bias-adjusted unless noted):\n"
              f"{json.dumps(stats, ensure_ascii=False)[:9000]}\n\nQUOTES:\n{json.dumps(qs, ensure_ascii=False)[:7000]}\n\n"
              "Write 4-6 bullets answering the question, then one line 'So what:' for the 90-day repeat metric. "
              "Return JSON {\"bullets\": [\"...\"], \"so_what\": \"...\"}")
    try:
        data = llm.complete_json(prompt, NARR_SYS, max_tokens=2500) or {}
    except (llm.QuotaExhausted, llm.LLMUnavailable):
        return {"bullets": _template(stats), "grounded": 1.0, "by": "template"}
    kept, total = [], 0
    for b in data.get("bullets", []):
        total += 1
        cites = re.findall(r"\[([^\]]+)\]", b)
        flat = [c.strip() for grp in cites for c in grp.split(",")]
        ok = flat and all((c in valid_ids) or (c.startswith("stat:") and c[5:] in valid_stats) for c in flat)
        if ok:
            kept.append(b)
    return {"bullets": kept, "so_what": data.get("so_what", ""), "grounded": round(len(kept) / total, 3) if total else 0,
            "by": llm.model_name()}


def _template(stats: dict) -> list[str]:
    out = []
    for k, v in stats.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "value" in v[0]:
            top = ", ".join(f"{x['value']} {x['share_adj']:.0%}" if "share_adj" in x else f"{x['value']} (n={x.get('n', '')})"
                            for x in v[:4])
            out.append(f"{k.replace('_', ' ').capitalize()}: {top} [stat:{k}]")
    return out[:6]


def run():
    tx = settings.taxonomy()
    df = pd.read_parquet(settings.POSTS_CODED)
    cl = settings.read_json(settings.CLUSTERS_FILE, {}) or {}
    for c in ("llm_reason_quote", "llm_unmet_need", "llm_post_service_expectation"):
        if c not in df:
            df[c] = ""
    df["nww"] = df["nothing_went_wrong"].astype(str).str.lower().eq("true")
    VOC = df[df["relevant"] & (df["family"] != "company")]
    UCV = VOC[(VOC["target"] == "uc") | VOC["mentions_uc"]]
    SUB = VOC[VOC["target"] == "substitute"]
    R, N = UCV[UCV["repeat_status"].isin(RET)], UCV[UCV["repeat_status"].isin(NON)]
    known = UCV[UCV["repeat_status"].isin(RET | NON)]
    themes = tx["themes"]

    cs = settings.read_json(settings.OUT / "clean_stats.json", {}) or {}
    corpus = {
        "funnel": {"collected": cs.get("raw", len(df)), "after_dedupe_clean": len(df), "in_scope": int(df["in_scope"].sum()),
                   "embedded": int(df["relevant_src"].isin(["llm", "model", "low_conf"]).sum()),
                   "llm_coded": int(df["coded_llm"].sum()), "relevant_customer_voice": int(len(VOC)),
                   "uc_customer_voice": int(len(UCV)), "repeat_status_known": int(len(known))},
        "by_source": df["source"].value_counts().to_dict(),
        "by_family": df["family"].value_counts().to_dict(),
        "by_target": df["target"].fillna("general").value_counts().to_dict(),
        "by_lang": df["lang"].value_counts().to_dict(),
        "by_year": df["date"].fillna("").str[:4].replace("", "unknown").value_counts().sort_index().to_dict(),
        "relevant_by_source": VOC["source"].value_counts().to_dict(),
        "date_range": [df["date"].dropna().min(), df["date"].dropna().max()],
        "label_sources": df.loc[df["in_scope"], "primary_theme_src"].value_counts().to_dict(),
    }

    meta = settings.read_json(settings.RAW / "_playstore_meta.json", {}) or {}
    ucm = next((m for m in meta.values() if m.get("target") == "uc"), {}) or {}
    rev = df[(df["source"] == "playstore") & (df["target"] == "uc") & df["rating"].notna()]
    sample_hist = rev["rating"].astype(int).value_counts(normalize=True).reindex(range(1, 6), fill_value=0).round(4).tolist()
    pop_hist = (np.array(ucm["histogram"]) / sum(ucm["histogram"])).round(4).tolist() if ucm.get("histogram") else None
    ALT = ["local_provider", "same_pro_direct", "neighbour_family", "whatsapp_society", "other_app", "diy",
           "in_house_help", "postponed"]
    silent_mask = ((VOC["nww"] & VOC["repeat_status"].isin(NON)) |
                   ((VOC["rating"].fillna(0) >= 4) & VOC["repeat_status"].isin(NON)) |
                   (VOC["next_need_handler"].isin(ALT) & ~VOC["repeat_status"].isin(RET)))
    SIL = VOC[silent_mask]
    bias = {
        "uc_playstore_rating_hist_sample": sample_hist, "uc_playstore_rating_hist_population": pop_hist,
        "uc_playstore_reviews_on_store": ucm.get("reviews"), "uc_playstore_ratings_on_store": ucm.get("ratings"),
        "negative_share_raw": prop(UCV, UCV["rating"].fillna(3) <= 2, w="w_rating")["p_raw"],
        "negative_share_adj": prop(UCV, UCV["rating"].fillna(3) <= 2, w="w_rating")["p_adj"],
        "silent_lens_n": int(len(SIL)), "silent_lens_share_of_voc": round(len(SIL) / max(1, len(VOC)), 4),
        "silent_lens_themes": wshare(SIL, "primary_theme"), "silent_lens_handlers": wshare(SIL, "next_need_handler"),
        "silent_lens_quotes": quotes(VOC, silent_mask, k=10),
        "substitute_app_voice_n": int(len(SUB)), "substitute_themes": wshare(SUB, "primary_theme"),
        "substitute_quotes": quotes(VOC, VOC["target"] == "substitute", k=6),
        "nothing_went_wrong_among_nonreturners": prop(N, N["nww"]),
    }

    node_of = {k: v.get("node", "N0") for k, v in themes.items()}
    tree = {}
    for nid, nd in tx["metric_nodes"].items():
        codes = [k for k, v in node_of.items() if v == nid]
        tree[nid] = {"label": nd["label"], "question": nd["question"], "themes": codes,
                     "share_of_nonreturn": prop(N, N["primary_theme"].isin(codes)) if len(N) else None,
                     "share_of_return": prop(R, R["primary_theme"].isin(codes)) if len(R) else None,
                     "share_of_uc_voice": prop(UCV, UCV["primary_theme"].isin(codes)),
                     "top_themes_in_nonreturn": wshare(N[N["primary_theme"].isin(codes)], "primary_theme", top=5)}

    srcs = VOC.groupby(["primary_theme", "source"]).size().unstack(fill_value=0)
    ctl = {"yes": 1.0, "partial": 0.5, "no": 0.0}
    opps = []
    for code, t in themes.items():
        if code == "T99_other":
            continue
        reach = prop(UCV, UCV["primary_theme"] == code)
        sn = prop(N, N["primary_theme"] == code)["p_adj"] if len(N) else 0
        sr = prop(R, R["primary_theme"] == code)["p_adj"] if len(R) else 0
        lift = (sn + 0.01) / (sr + 0.01)
        sil = prop(SIL, SIL["primary_theme"] == code)["p_adj"] if len(SIL) else 0
        n_src = int((srcs.loc[code] >= 5).sum()) if code in srcs.index else 0
        n_all = int((VOC["primary_theme"] == code).sum())
        evidence = min(1.0, math.log10(max(1, n_all)) / 3) * min(1.0, 0.4 + 0.2 * n_src)
        driver = code in ("T17_planned_habit", "T18_trust_delight")
        c = ctl.get(t["controllable"], 0)
        if driver:
            impact, lift_c = sr, min(1 / max(lift, 0.2), 5.0)
        else:
            impact, lift_c = 0.5 * sn + 0.5 * sil, min(lift, 5.0)
        score = impact * lift_c * c * evidence * 100
        nww_t = prop(N[N["primary_theme"] == code], N.loc[N["primary_theme"] == code, "nww"]) if len(N) else {"p_adj": 0}
        opps.append({"code": code, "label": t["label"], "node": t["node"], "controllable": t["controllable"],
                     "kind": "returner driver" if driver else "barrier", "n": n_all, "reach_adj": reach["p_adj"],
                     "reach_ci": reach["ci"], "share_nonreturn": round(sn, 4), "share_return": round(sr, 4),
                     "lift": round(lift, 2), "silent_share": round(sil, 4), "nww_share": nww_t.get("p_adj", 0),
                     "n_sources": n_src, "evidence": round(evidence, 2), "score": round(score, 3),
                     "quotes": quotes(VOC, VOC["primary_theme"] == code, k=4, by="source")})
    opps.sort(key=lambda o: (o["kind"] != "barrier", -o["score"]))

    Q = {}
    qtext = tx["questions"]

    s1 = {"expectation_types": wshare(UCV, "expectations", explode=True),
          "expectation_types_returners": wshare(R, "expectations", explode=True),
          "expectation_types_nonreturners": wshare(N, "expectations", explode=True),
          "expectation_phrases": [{"value": k, "n": int(v)} for k, v in UCV["llm_post_service_expectation"].str.lower()
                                  .str.strip().replace("", np.nan).dropna().value_counts().head(15).items()],
          "after_service_support_share": prop(UCV, UCV["primary_theme"] == "T14_after_service_support"),
          "same_pro_expectation_share": prop(UCV, UCV["expectations"].str.contains("same_professional"))}
    Q["Q1"] = (s1, quotes(UCV, UCV["expectations"] != "", k=10, by="expectations"))

    s2 = {"triggers": wshare(VOC, "need_trigger"), "triggers_returners": wshare(R, "need_trigger"),
          "triggers_nonreturners": wshare(N, "need_trigger"),
          "trigger_by_category": crosstab(VOC, "category_final", "need_trigger", top_cols=6),
          "rule_trigger_words": wshare(VOC, "triggers", explode=True)}
    Q["Q2"] = (s2, quotes(VOC, VOC["need_trigger"].isin(["planned_routine", "reactive_breakdown", "life_event", "seasonal"]), k=10, by="need_trigger"))

    s3 = {"handler": wshare(VOC, "next_need_handler"), "handler_uc_customers": wshare(UCV, "next_need_handler"),
          "handler_nonreturners": wshare(N, "next_need_handler"),
          "handler_by_category": crosstab(VOC[~VOC["next_need_handler"].isin(["none_mentioned", "uncertain"])], "category_final",
                                          "next_need_handler", top_cols=8)}
    Q["Q3"] = (s3, quotes(VOC, ~VOC["next_need_handler"].isin(["none_mentioned", "uncertain", "uc", ""]), k=10, by="next_need_handler"))

    s4 = {"themes_returners": wshare(R, "primary_theme"), "themes_nonreturners": wshare(N, "primary_theme"),
          "repeat_status_mix": wshare(UCV, "repeat_status", drop=("", "uncertain"))}
    q4 = quotes(UCV, UCV["repeat_status"].isin(RET), k=6) + quotes(UCV, UCV["repeat_status"].isin(NON), k=8)
    Q["Q4"] = (s4, q4)

    s5 = {"alternatives_mentioned": wshare(VOC, "alternatives", explode=True),
          "alternatives_by_city": crosstab(VOC.assign(alt1=VOC["alternatives"].str.split("|").str[0]), "city", "alt1", top_cols=8),
          "same_pro_direct_share": prop(VOC, VOC["alternatives"].str.contains("same_pro_direct") |
                                        (VOC["next_need_handler"] == "same_pro_direct")),
          "society_whatsapp_share": prop(VOC, VOC["alternatives"].str.contains("whatsapp_society") |
                                         (VOC["next_need_handler"] == "whatsapp_society"))}
    Q["Q5"] = (s5, quotes(VOC, VOC["alternatives"] != "", k=10, by="alternatives"))

    lift_rows = sorted([{"value": o["code"], "label": o["label"], "share_nonreturn": o["share_nonreturn"],
                         "share_return": o["share_return"], "lift": o["lift"]} for o in opps], key=lambda r: -r["lift"])
    s6 = {"theme_lift_nonreturn_vs_return": lift_rows[:8], "theme_lift_return_vs_nonreturn": lift_rows[-6:],
          "planned_share_returners": prop(R, R["need_trigger"] == "planned_routine") if len(R) else None,
          "planned_share_nonreturners": prop(N, N["need_trigger"] == "planned_routine") if len(N) else None,
          "nothing_went_wrong_nonreturners": bias["nothing_went_wrong_among_nonreturners"],
          "handler_returners": wshare(R, "next_need_handler"), "handler_nonreturners": wshare(N, "next_need_handler")}
    Q["Q6"] = (s6, quotes(UCV, UCV["repeat_status"].isin(RET | NON) & UCV["nww"], k=6) +
               quotes(UCV, UCV["repeat_status"].isin(RET), k=4))

    def nonret_rate(col, explode=False):
        d = known[[col, "repeat_status", "w_rating"]].copy()
        d[col] = d[col].fillna("").astype(str)
        if explode:
            d[col] = d[col].str.split("|"); d = d.explode(col)
        d = d[~d[col].isin(["", "unknown", "nan", "uncertain"])]
        rows = []
        for v, g in d.groupby(col):
            if len(g) >= 15:
                pr = prop(g, g["repeat_status"].isin(NON))
                rows.append({"value": v, "n": pr["n"], "nonreturn_rate_adj": pr["p_adj"], "ci": pr["ci"]})
        return sorted(rows, key=lambda r: -r["n"])[:12]

    s7 = {"theme_by_category": crosstab(UCV, "category_final"), "theme_by_city": crosstab(UCV, "city"),
          "theme_by_household": crosstab(UCV, "household_final"), "theme_by_acquisition": crosstab(UCV, "acq_final"),
          "nonreturn_rate_by_category": nonret_rate("category_final"), "nonreturn_rate_by_city": nonret_rate("city"),
          "nonreturn_rate_by_household": nonret_rate("household_final"), "nonreturn_rate_by_acquisition": nonret_rate("acq_final")}
    Q["Q7"] = (s7, quotes(UCV, (UCV["city"] != "") | (UCV["household_final"] != ""), k=8, by="category_final"))

    s8 = {"unmet_need_groups": [{"value": g.get("name"), "n": g["n"], "share_adj": g["share_of_coded"],
                                 "examples": g["examples"][:4], "top_categories": g["top_categories"]} for g in cl.get("unmet", [])],
          "emergent_clusters_new": [{"value": c["name"], "n": c["size"], "summary": c.get("summary", "")}
                                    for c in cl.get("clusters", []) if str(c.get("maps_to", "")).upper() == "NEW"]}
    Q["Q8"] = (s8, quotes(VOC, VOC["llm_unmet_need"].fillna("").str.len() > 3, k=10))

    questions = {}
    for qid, (stats, qs) in Q.items():
        print(f"  {qid} ...")
        nar = narrate(qid, qtext[qid], stats, qs)
        questions[qid] = {"question": qtext[qid], "stats": stats, "quotes": qs, "narrative": nar}

    competition = {}
    APPV = VOC[(VOC["family"] == "app_review") & VOC["app"].fillna("").ne("")]
    for app_name, g in APPV.groupby("app"):
        if app_name == "Urban Company" or len(g) < 150:
            continue
        bar = wshare(g[~g["primary_theme"].isin(["T17_planned_habit", "T18_trust_delight"])], "primary_theme", top=4)
        drv = wshare(g[g["primary_theme"].isin(["T17_planned_habit", "T18_trust_delight"])], "primary_theme", top=2)
        qs = quotes(VOC, (VOC["app"] == app_name) & (VOC["family"] == "app_review"), k=10)
        item = {"n": int(len(g)), "barriers": bar, "drivers": drv, "quotes": qs[:6]}
        if llm.available() and qs:
            try:
                d = llm.complete_json(
                    f"Competitor app: {app_name}. Top complaint reasons (shares): {json.dumps(bar)}. Top praise reasons: "
                    f"{json.dumps(drv)}. Quotes: {json.dumps(qs, ensure_ascii=False)[:5000]}\n\nReturn JSON "
                    '{"strength": "...", "weakness": "...", "lesson_for_uc": "..."} - each max 20 words, specific, '
                    "grounded in the quotes, each ending with 1-2 post ids in [brackets]. lesson_for_uc must be a "
                    "customer-side product idea for Urban Company - no discounts, pricing, memberships or changes to "
                    "how professionals are paid or managed.", NARR_SYS, max_tokens=600) or {}
                ids = {q["id"] for q in qs}
                for k in ("strength", "weakness", "lesson_for_uc"):
                    v = str(d.get(k, ""))
                    cited = re.findall(r"\[([^\]]+)\]", v)
                    if v and all(c.strip() in ids for grp in cited for c in grp.split(",")):
                        item[k] = v
            except (llm.QuotaExhausted, llm.LLMUnavailable):
                pass
        competition[app_name] = item

    comp = df[df["family"] == "company"]
    kw = re.compile(r"repeat|retention|retain|cohort|frequency|habit|existing customer|cross.?sell|NPS|transacting", re.I)
    company = [{"doc": json.loads(m).get("doc", "") if m else "", "text": t[:600]}
               for t, m in zip(comp["full"], comp.get("meta_json", [""] * len(comp))) if kw.search(t)][:15]

    llm.flush_usage("insights")
    grounded = [q["narrative"].get("grounded", 0) for q in questions.values()]
    out = {"corpus": corpus, "bias": bias, "metric_tree": tree, "opportunities": opps, "questions": questions,
           "competition": competition,
           "company_lens": company, "clusters_summary": [{k: c[k] for k in ("cluster", "name", "size", "maps_to", "summary", "controllable")}
                                                         for c in cl.get("clusters", [])],
           "grounding": {"mean_bullets_kept": round(float(np.mean(grounded)), 3) if grounded else None},
           "taxonomy": {k: {"label": v["label"], "node": v["node"], "controllable": v["controllable"]} for k, v in themes.items()},
           "metric_nodes": tx["metric_nodes"], "demo": settings.is_demo(),
           "llm": settings.read_json(settings.USAGE_FILE, {}), "propagation": settings.read_json(settings.EVALS / "propagation.json", {})}
    settings.write_json(settings.INSIGHTS_FILE, out)
    top = ", ".join(f"{o['label']} ({o['score']:.1f})" for o in opps if o["kind"] == "barrier")
    drv = ", ".join(f"{o['label']} ({o['score']:.1f})" for o in opps if o["kind"] != "barrier")
    print(f"  insights written.\n  Barriers ranked: {top}\n  Returner drivers: {drv}\n"
          f"  UC voice {len(UCV):,} | returners {len(R):,} | non-returners {len(N):,} | silent lens {len(SIL):,}")
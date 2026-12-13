from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from engine import llm, settings

ENUMS = {
    "speaker": ["customer", "professional", "other"],
    "repeat_status": ["returned", "did_not_return", "will_return", "will_not_return", "first_time", "unclear"],
    "need_trigger": ["planned_routine", "reactive_breakdown", "life_event", "seasonal", "self_care", "unclear"],
    "next_need_handler": ["uc", "local_provider", "same_pro_direct", "neighbour_family", "whatsapp_society",
                          "other_app", "diy", "in_house_help", "brand_service", "postponed", "none_mentioned"],
    "household": ["family_with_kids", "elderly_at_home", "couple", "single_or_shared", "renter", "homeowner",
                  "gated_society", ""],
    "acquisition": ["referral", "ads_social", "search", "app_store", "moved_city", "offline", ""],
}


def _u(pid: str) -> float:
    return int(hashlib.md5(("s7|" + pid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def build_plan(budget: int | None = None) -> pd.DataFrame:
    budget = budget or settings.engine_cfg()["llm_budget"]
    df = pd.read_parquet(settings.POSTS_CLEAN, columns=["id", "family", "target", "rating_bucket", "signal",
                                                         "in_scope", "low_info"])
    U = df[df["in_scope"] & ~df["low_info"] & (df["family"] != "company")].copy()
    U["sig"] = np.where(U["signal"] >= 3, "hi", "lo")
    U["stratum"] = U["family"] + "|" + U["target"].fillna("general") + "|" + U["rating_bucket"] + "|" + U["sig"]
    N = U.groupby("stratum").size()
    boost = pd.Series({s: (2.0 if s.endswith("|hi") else 1.0) * (1.5 if not s.startswith("app_review") else 1.0)
                       for s in N.index})
    half = budget / 2
    prop = half * N / N.sum()
    w = np.sqrt(N) * boost
    extra = half * w / w.sum()
    n = np.minimum(N, np.maximum(1, np.round(prop + extra))).astype(int)
    U["u"] = U["id"].map(_u)
    U["rank"] = U.groupby("stratum")["u"].rank(method="first")
    U["n_s"] = U["stratum"].map(n)
    U["N_s"] = U["stratum"].map(N)
    S = U[U["rank"] <= U["n_s"]].copy()
    S["pi"] = S["n_s"] / S["N_s"]
    S = S[["id", "stratum", "pi"]]
    S.to_parquet(settings.SAMPLE_PLAN, index=False)
    print(f"  sample plan: {len(S):,} posts from {len(U):,} across {len(N)} strata")
    return S


SYSTEM = """You are a qualitative researcher coding public Indian posts about home services (Urban Company and alternatives).
Code each post strictly from its text. Never invent facts. Posts may be English, Hindi or Hinglish.

Business question: why do customers book (or not book) another home service within 90 days of a completed booking?

Field rules:
- relevant: true only if the post describes a customer's/household's own need, booking, service experience, choice of provider, or decision to return/not return. Ads, jokes, news, stock talk, generic praise with no content ("good app"), and posts written by service professionals about their work => false.
- speaker: customer | professional | other
- service_category: one of {cats}
- repeat_status: use ONLY what the post explicitly says about this customer's own past or future use. returned = says they used it again / regularly / 'nth time'; did_not_return = says they stopped, switched, uninstalled or went elsewhere; will_return = says they will book/use it again; will_not_return = says THEY will not use/book it again ('never using again', 'deleting the app'); first_time = says it was their first booking; unclear = anything else. Anger, low stars, 'worst', 'not recommended', 'avoid' or warning OTHERS ('don't book') is NOT a return signal -> unclear. Recommending to others is NOT will_return -> unclear.
- nothing_went_wrong: true if the service itself was fine/good yet they did not or will not book again (or used someone else next time); false if a failure drove the outcome; null if not applicable.
- need_trigger: planned_routine | reactive_breakdown | life_event (festival, guests, moving, wedding) | seasonal | self_care (salon/spa) | unclear
- next_need_handler: who handled the NEXT need (same or different service): {handlers}. Use none_mentioned unless the post names who they used instead or next.
- post_service_expectation: what they expected after the job was done (<=12 words) or ""
- primary_theme: ONE code from the theme list; secondary_themes: up to 2 more codes
- reason_quote: VERBATIM words copied from the post (<=20 words) that best explain their return/non-return or choice; "" if none
- unmet_need: the underlying customer-side need in plain English (<=12 words) or ""
- city: Indian city if stated, else ""; household: {households}; acquisition: {acq}
- severity: 1 (mild) | 2 | 3 (strong); confidence: 0-1 how sure you are about primary_theme

Theme codes:
{themes}

Return JSON: {{"items": [{{"id": "...", "relevant": true, "speaker": "...", "service_category": "...", "repeat_status": "...",
"nothing_went_wrong": null, "need_trigger": "...", "next_need_handler": "...", "post_service_expectation": "",
"primary_theme": "T..", "secondary_themes": [], "reason_quote": "", "unmet_need": "", "city": "", "household": "",
"acquisition": "", "severity": 1, "confidence": 0.8}}]}} - one object per input post, same ids."""


def system_prompt() -> str:
    tx = settings.taxonomy()
    themes = "\n".join(f"{k}: {v['label']} - {v['desc']}" for k, v in tx["themes"].items())
    cats = ", ".join(list(tx["categories"]) + ["other", "unknown"])
    return SYSTEM.format(cats=cats, handlers=" | ".join(ENUMS["next_need_handler"]),
                         households=" | ".join(e for e in ENUMS["household"] if e) + " | \"\"",
                         acq=" | ".join(e for e in ENUMS["acquisition"] if e) + " | \"\"", themes=themes)


def _coerce(o: dict) -> dict:
    tx = settings.taxonomy()
    out = {"id": str(o.get("id", ""))}
    out["relevant"] = bool(o.get("relevant", False))
    for k, vals in ENUMS.items():
        v = str(o.get(k, "") or "").strip().lower()
        out[k] = v if v in vals else (vals[-1] if "" not in vals else "")
    cat = str(o.get("service_category", "unknown")).strip().lower()
    out["service_category"] = cat if cat in tx["categories"] or cat in ("other", "unknown") else "unknown"
    nw = o.get("nothing_went_wrong")
    out["nothing_went_wrong"] = nw if isinstance(nw, bool) else None
    th = str(o.get("primary_theme", "T99_other")).strip()
    codes = list(tx["themes"])
    match = [c for c in codes if c == th or c.split("_")[0] == th.split("_")[0]]
    out["primary_theme"] = match[0] if match else "T99_other"
    sec = o.get("secondary_themes") or []
    out["secondary_themes"] = [c for s in sec for c in codes if c.split("_")[0] == str(s).split("_")[0]][:2]
    for k, n in (("post_service_expectation", 120), ("reason_quote", 220), ("unmet_need", 120), ("city", 40)):
        out[k] = str(o.get(k, "") or "")[:n]
    try:
        out["severity"] = int(o.get("severity", 1))
    except (TypeError, ValueError):
        out["severity"] = 1
    try:
        out["confidence"] = float(o.get("confidence", 0.5))
    except (TypeError, ValueError):
        out["confidence"] = 0.5
    return out


def code_batch(rows: list[dict]) -> list[dict]:
    payload = [{"id": r["id"], "source": r["source"], "rating": r.get("rating"),
                "text": r["full"][:700]} for r in rows]
    data = llm.complete_json("Code these posts:\n" + json.dumps(payload, ensure_ascii=False), system_prompt())
    items = (data or {}).get("items", []) if isinstance(data, dict) else (data or [])
    got = {str(i.get("id")): _coerce(i) for i in items if isinstance(i, dict)}
    return [dict(got[r["id"]], coder=llm.model_name()) for r in rows if r["id"] in got]


def rule_code(r: dict) -> dict:
    rep = {"returned": "returned", "not_returned": "did_not_return", "intends_return": "will_return"}.get(r["repeat_rule"], "unclear")
    alts = (r["alternatives"] or "").split("|")
    themes = [t for t in (r["rule_themes"] or "").split("|") if t] or ["T99_other"]
    trig = (r["triggers"] or "").split("|")[0] or "unclear"
    rating = r.get("rating")
    good = rating is not None and not pd.isna(rating) and rating >= 4
    return {"id": r["id"], "relevant": bool(r["in_scope"] and r["words"] >= 5), "speaker": "customer",
            "service_category": r["category"], "repeat_status": rep,
            "nothing_went_wrong": True if (good and rep == "did_not_return") else (False if rep == "did_not_return" else None),
            "need_trigger": trig, "next_need_handler": alts[0] if alts[0] else "none_mentioned",
            "post_service_expectation": (r["expectations"] or "").split("|")[0].replace("_", " "),
            "primary_theme": themes[0], "secondary_themes": themes[1:3], "reason_quote": " ".join(r["full"].split()[:20]),
            "unmet_need": "", "city": r["city"], "household": (r["household"] or "").split("|")[0],
            "acquisition": r["acquisition"], "severity": 2 if (rating is not None and not pd.isna(rating) and rating <= 2) else 1,
            "confidence": 0.4, "coder": "rule"}


def run(limit: int | None = None, resample: bool = False, budget: int | None = None):
    plan = build_plan(budget) if (resample or budget or not settings.SAMPLE_PLAN.exists()) else pd.read_parquet(settings.SAMPLE_PLAN)
    posts = pd.read_parquet(settings.POSTS_CLEAN)
    posts = posts[posts["id"].isin(set(plan["id"]))]
    done = {r["id"] for r in settings.read_jsonl(settings.LLM_CODES)}
    todo = posts[~posts["id"].isin(done)].sort_values("signal", ascending=False)
    if limit:
        todo = todo.head(limit)
    print(f"  {len(done):,} already coded, {len(todo):,} to code with provider={llm.provider()}")
    if not llm.available():
        print("  ! no LLM key -> using RULE coder (fine for a dry run; set GEMINI_API_KEY for real coding)")
        settings.write_jsonl(settings.LLM_CODES, [rule_code(r) for r in todo.to_dict("records")], mode="a")
        return
    bs = settings.engine_cfg()["batch_size"]
    recs = todo.to_dict("records")
    n_batches = math.ceil(len(recs) / bs)
    coded = 0
    try:
        for b in range(n_batches):
            chunk = recs[b * bs:(b + 1) * bs]
            try:
                res = code_batch(chunk)
            except llm.QuotaExhausted:
                raise
            except Exception as e:
                print(f"   batch {b + 1} failed: {str(e)[:160]}")
                continue
            settings.write_jsonl(settings.LLM_CODES, res, mode="a")
            coded += len(res)
            if (b + 1) % 10 == 0 or b + 1 == n_batches:
                print(f"   batch {b + 1}/{n_batches}  coded {coded:,}")
    except llm.QuotaExhausted:
        print(f"\n  daily quota reached after {coded:,} posts. Everything is saved - rerun `python pipeline.py extract` tomorrow"
              " (or set GROQ_API_KEY + LLM_PROVIDER=groq to continue now).")
    finally:
        llm.flush_usage("extract")
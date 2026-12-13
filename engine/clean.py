from __future__ import annotations

import re

import pandas as pd

from engine import settings
from engine.textutil import first_group, lang_of, match_groups, norm_key, scrub

UC = re.compile(r"urban ?company|urban ?clap|urbanclap|\buc\b|insta ?help|\bu\.c\.", re.I)
FOREIGN = re.compile(r"\b(dubai|abu dhabi|sharjah|ajman|uae|singapore|riyadh|jeddah|dammam|saudi|sydney|melbourne|"
                     r"brisbane|perth|aed|sgd|sar|dirham|aud)\b|\$\s?\d", re.I)

THEME_RULES = [
    ("T05_same_pro_offplatform", r"personal (number|no|contact)|call(ed)? (him|her) directly|outside (the )?app|without (the )?app|gave (me )?(his|her) number"),
    ("T03_category_unaware", r"(didn'?t|did not|never) know (that )?(uc|urban ?company|they) (also )?(do|does|offer|provide)"),
    ("T10_same_pro_unavailable", r"same (professional|person|beautician|technician|didi|guy).{0,40}(not available|unavailable|couldn'?t|can'?t|never)"),
    ("T11_slot_or_urgency", r"no slots?|slots? (not|un)available|not available (in|for) my|earliest slot|urgent|emergency|same day"),
    ("T12_cancel_noshow", r"cancel+ed|no.?show|didn'?t (come|turn up|show)|never (came|showed)|late by|delay(ed)?|reschedul"),
    ("T13_bill_shock_upsell", r"extra (charge|money|cost)|hidden (charge|cost)|bill (was|came)|upsell|spare parts?|parts? cost|inflated|overcharg"),
    ("T14_after_service_support", r"refund|warranty|customer (care|support)|chat support|no one (responds|replied)|complain\w*|ticket|redo"),
    ("T15_app_booking_friction", r"app (crash|hang|not working|is slow)|otp|login|payment (failed|deducted)|can'?t (book|find)|bug"),
    ("T21_safety_privacy", r"theft|stole|stolen|unsafe|safety|harass|misbehav"),
    ("T08_price_value", r"expensive|costly|overpriced|too (high|much)|mehenga|price (is|are) (high|too)|charges? (are|is) (high|too)"),
    ("T07_small_job_mismatch", r"small (job|work|fix|repair)|minor (fix|work|repair)|visit(ing)? charge|minimum (order|charge|booking)|just (a|one) (tap|switch|fan)"),
    ("T09_inconsistent_quality", r"different (professional|person|guy) (each|every)|inconsistent|hit or miss|first (time|visit) (was )?(good|great).{0,60}(second|next|this time)|quality (has )?(dropped|declined|gone down)"),
    ("T20_in_house_help", r"(our|my) (maid|cook|house help|bai|didi)|kaamwali|full.?time help"),
    ("T19_diy_or_postpone", r"\bdiy\b|did it myself|fixed it myself|khud|postpon|put it off|lived with it"),
    ("T06_local_default", r"local (guy|wala|plumber|electrician|parlou?r|salon|vendor|technician)|society (plumber|electrician)|watchman|neighbou?r"),
    ("T22_life_event_one_off", r"move.?(in|out)|shifting|new (flat|house|home)|diwali|wedding|festival|guests"),
    ("T16_not_decision_maker", r"(my )?(wife|husband|mom|mother|landlord|owner) (books|handles|decides|takes care)"),
    ("T17_planned_habit", r"every (month|\d+ months)|regular(ly)? (book|use)|monthly|routine|been using for years|always book"),
    ("T18_trust_delight", r"excellent|amazing|very professional|hygien\w*|thorough|satisfied|great (job|service|experience)|highly recommend"),
]
THEME_RE = [(c, re.compile(p, re.I)) for c, p in THEME_RULES]
APP_CATEGORY = {"snabbit": "home_help_maid", "pronto": "home_help_maid", "yes madam": "salon_women",
                "housejoy": "cleaning", "nobroker": "cleaning", "justdial": None, "sulekha": None}


def rule_tags(text: str, rating, family: str, app: str, meta: dict) -> dict:
    tx = settings.taxonomy()
    cats = match_groups(text, tx["categories"])
    if not cats and app and APP_CATEGORY.get(app.lower()):
        cats = [APP_CATEGORY[app.lower()]]
    rep = match_groups(text, tx["repeat_signals"])
    repeat = "not_returned" if "not_returned" in rep else "returned" if "returned" in rep else \
        "intends_return" if "intends_return" in rep else "none"
    alts = match_groups(text, tx["alternatives"])
    trig = match_groups(text, tx["triggers"])
    exp = match_groups(text, tx["expectations"])
    hh = match_groups(text, tx["household"])
    acq = first_group(text, tx["acquisition"])
    city = first_group(text, tx["cities"]) or (meta or {}).get("city_hint")
    themes = [c for c, rx in THEME_RE if rx.search(text)]
    if rating is not None and rating <= 2 and not themes:
        themes = ["T99_other"]
    signal = (repeat != "none") * 2 + len(alts) * 2 + len(exp) + len(trig) + (len(hh) > 0) + (acq is not None) \
        + (len(text.split()) > 40) + len(themes)
    return {"categories": "|".join(cats), "category": cats[0] if cats else "unknown", "city": city or "",
            "household": "|".join(hh), "acquisition": acq or "", "alternatives": "|".join(alts),
            "repeat_rule": repeat, "triggers": "|".join(trig), "expectations": "|".join(exp),
            "rule_themes": "|".join(themes), "signal": int(signal)}


def run() -> pd.DataFrame:
    rows = []
    for f in sorted(settings.RAW.glob("*.jsonl")):
        rows.extend(settings.read_jsonl(f))
    if not rows:
        raise SystemExit("No raw data. Run: python pipeline.py collect")
    df = pd.DataFrame(rows)
    n0 = len(df)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["text"] = df["text"].map(scrub)
    df["title"] = df["title"].map(scrub)
    df["full"] = (df["title"] + ". " + df["text"]).str.strip(". ").str.strip()
    df = df[df["full"].str.len() >= 3]
    df = df[~df["full"].str.contains(r"^\[(deleted|removed)\]$", regex=True)]
    df["words"] = df["full"].str.split().str.len()
    df["dkey"] = df["full"].map(norm_key)
    long_ = df["words"] >= 6
    dup = long_ & df.duplicated(subset=["family", "dkey"], keep="first")
    df = df[~dup].copy()
    n_dedup = int(dup.sum())
    df["lang"] = df["full"].map(lang_of)
    df["foreign"] = df["full"].str.contains(FOREIGN)
    df["mentions_uc"] = df["full"].str.contains(UC)
    df["low_info"] = df["words"] < 5
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_bucket"] = df["rating"].map(lambda r: "na" if pd.isna(r) else ("1-2" if r <= 2 else "3" if r == 3 else "4-5"))
    metas = df["meta"].tolist() if "meta" in df else [{}] * len(df)
    tags = [rule_tags(t, (None if pd.isna(r) else int(r)), fam, app or "", m if isinstance(m, dict) else {})
            for t, r, fam, app, m in zip(df["full"], df["rating"], df["family"], df["app"].fillna(""), metas)]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(tags)], axis=1)
    topical = df["mentions_uc"] | ((df["categories"] != "") & ((df["alternatives"] != "") | (df["triggers"] != "")
                                                              | (df["repeat_rule"] != "none") | (df["expectations"] != "")))
    df["in_scope"] = (df["family"].isin(["app_review", "complaint", "manual"]) | topical) & ~df["foreign"]
    df.loc[df["family"] == "company", "in_scope"] = False
    df["meta"] = df["meta"].map(lambda m: m if isinstance(m, dict) else {})
    df["subreddit"] = df["meta"].map(lambda m: m.get("subreddit", ""))
    df["meta_json"] = df["meta"].map(lambda m: __import__("json").dumps(m, ensure_ascii=False))
    df = df.drop(columns=["meta", "dkey"])
    df.to_parquet(settings.POSTS_CLEAN, index=False)
    stats = {"raw": n0, "after_clean": len(df), "duplicates_removed": n_dedup,
             "foreign_flagged": int(df["foreign"].sum()), "in_scope": int(df["in_scope"].sum()),
             "company_docs": int((df["family"] == "company").sum()),
             "by_source": df["source"].value_counts().to_dict(), "by_family": df["family"].value_counts().to_dict(),
             "by_lang": df["lang"].value_counts().to_dict()}
    settings.write_json(settings.OUT / "clean_stats.json", stats)
    print(f"  raw {n0:,} -> clean {len(df):,} (dupes {n_dedup:,}, foreign {stats['foreign_flagged']:,}) -> in scope {stats['in_scope']:,}")
    return df

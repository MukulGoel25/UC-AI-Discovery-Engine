from __future__ import annotations

import numpy as np
import pandas as pd
from engine import embed, settings
from engine.mlkit import SoftmaxLR, accuracy, cross_val_proba, macro_f1

TARGETS = ["relevant", "repeat_status", "primary_theme", "next_need_handler", "need_trigger", "nothing_went_wrong"]
RULE_COLS = ["repeat_rule", "alternatives", "triggers", "rule_themes", "rating_bucket", "family", "expectations", "category"]


def _rule_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    vocab = []
    for c in RULE_COLS:
        vals = set()
        for v in df[c].fillna("").astype(str):
            vals.update(x for x in v.split("|") if x)
        vocab += [f"{c}={x}" for x in sorted(vals)]
    idx = {v: i for i, v in enumerate(vocab)}
    M = np.zeros((len(df), len(vocab)), dtype=np.float32)
    for c in RULE_COLS:
        for r, v in enumerate(df[c].fillna("").astype(str)):
            for x in v.split("|"):
                if x:
                    M[r, idx[f"{c}={x}"]] = 1.0
    return M * 0.5, vocab


def rating_weights(df: pd.DataFrame) -> pd.Series:
    meta = settings.read_json(settings.RAW / "_playstore_meta.json", {}) or {}
    w = pd.Series(1.0, index=df.index)
    for app, m in meta.items():
        hist = m.get("histogram")
        if not hist or sum(hist) == 0:
            continue
        pop = np.array(hist, dtype=float) / sum(hist)
        mask = (df["source"] == "playstore") & (df["app"] == app) & df["rating"].notna()
        if not mask.any():
            continue
        samp = df.loc[mask, "rating"].astype(int).value_counts(normalize=True).reindex(range(1, 6), fill_value=0).values
        ratio = np.where(samp > 0, pop / np.maximum(samp, 1e-9), 1.0)
        w.loc[mask] = df.loc[mask, "rating"].astype(int).map(lambda s: float(np.clip(ratio[s - 1], 0.1, 10)))
    uc = next((m for m in meta.values() if m.get("target") == "uc" and m.get("histogram")), None)
    if uc:
        pop = np.array(uc["histogram"], dtype=float) / sum(uc["histogram"])
        mask = (df["source"] == "appstore") & df["rating"].notna()
        if mask.any():
            samp = df.loc[mask, "rating"].astype(int).value_counts(normalize=True).reindex(range(1, 6), fill_value=0).values
            ratio = np.where(samp > 0, pop / np.maximum(samp, 1e-9), 1.0)
            w.loc[mask] = df.loc[mask, "rating"].astype(int).map(lambda s: float(np.clip(ratio[s - 1], 0.1, 10)))
    return w


def run():
    cfg = settings.engine_cfg()
    df = pd.read_parquet(settings.POSTS_CLEAN)
    codes = pd.DataFrame(settings.read_jsonl(settings.LLM_CODES)).drop_duplicates("id", keep="last")
    if codes.empty:
        raise SystemExit("No LLM codes yet. Run: python pipeline.py extract")
    Z, ids = embed.load()
    pos = {i: k for k, i in enumerate(ids)}
    emb_ok = df["id"].isin(pos)
    E = df[emb_ok].reset_index()
    R, _ = _rule_matrix(E)
    X = np.hstack([Z[[pos[i] for i in E["id"]]], R])
    row_of = {i: k for k, i in enumerate(E["id"])}
    codes = codes[codes["id"].isin(row_of)]
    codes = codes.set_index("id")
    report = {"n_train": int(len(codes)), "coder": codes["coder"].value_counts().to_dict() if "coder" in codes else {}}
    preds = {}
    for t in TARGETS:
        y = codes[t]
        if t == "primary_theme":
            y = y[codes["relevant"] == True]
        if t == "nothing_went_wrong":
            y = y.dropna().astype(bool)
        y = y.astype(str)
        if y.nunique() < 2 or len(y) < 30:
            print(f"  {t}: not enough labelled variety ({len(y)} rows) - LLM labels only")
            continue
        Xt = X[[row_of[i] for i in y.index]]
        proba, classes = cross_val_proba(lambda: SoftmaxLR(), Xt, y.values, k=5)
        yhat = classes[proba.argmax(1)]
        conf = proba.max(1)
        hi = conf >= cfg["min_conf"]
        yv = y.values
        report[t] = {"n": int(len(y)), "acc": round(accuracy(yv, yhat), 3),
                     "macro_f1": round(macro_f1(yv, yhat), 3),
                     "acc_at_conf": round(accuracy(yv[hi], yhat[hi]), 3) if hi.any() else None,
                     "coverage_at_conf": round(float(hi.mean()), 3)}
        clf = SoftmaxLR().fit(Xt, yv)
        P = clf.predict_proba(X)
        preds[t] = (clf.classes_[P.argmax(1)], P.max(1))
        print(f"  {t:20s} held-out agreement with LLM {report[t]['acc']:.0%} (macro-F1 {report[t]['macro_f1']:.2f}); "
              f"{report[t]['coverage_at_conf']:.0%} of posts above conf {cfg['min_conf']}")
    for t in TARGETS:
        final, src, conf = [], [], []
        pv, pc = preds.get(t, (None, None))
        lab = codes[t].to_dict()
        for i, pid in enumerate(df["id"]):
            if pid in lab:
                v = lab[pid]
                final.append(str(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else "")
                src.append("llm"); conf.append(1.0)
            elif pid in row_of and pv is not None:
                k = row_of[pid]
                ok = pc[k] >= cfg["min_conf"]
                final.append(str(pv[k]) if ok else "uncertain"); src.append("model" if ok else "low_conf"); conf.append(float(pc[k]))
            else:
                final.append(""); src.append("none"); conf.append(0.0)
        df[t], df[t + "_src"], df[t + "_conf"] = final, src, conf
    df["relevant"] = df["relevant"].map({"True": True, "False": False, "true": True, "false": False}).fillna(False)
    df.loc[df["family"] == "company", "relevant"] = False
    df.loc[~df["in_scope"], "relevant"] = False
    for f in ("reason_quote", "unmet_need", "post_service_expectation", "service_category", "household", "acquisition",
              "secondary_themes", "severity", "speaker"):
        if f in codes.columns:
            m = codes[f].to_dict()
            df["llm_" + f] = df["id"].map(lambda i: m.get(i, ""))
            if f == "secondary_themes":
                df["llm_" + f] = df["llm_" + f].map(lambda v: "|".join(v) if isinstance(v, list) else str(v or ""))
            elif f == "severity":
                df["llm_" + f] = pd.to_numeric(df["llm_" + f], errors="coerce").fillna(0).astype(int)
            else:
                df["llm_" + f] = df["llm_" + f].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    for c in ("llm_service_category", "llm_household", "llm_acquisition"):
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["category_final"] = np.where(df["llm_service_category"].isin(["", "unknown", "other", "nan"]),
                                    df["category"], df["llm_service_category"])
    df["household_final"] = np.where(df["llm_household"].isin(["", "nan"]),
                                     df["household"].str.split("|").str[0], df["llm_household"])
    df["acq_final"] = np.where(df["llm_acquisition"].isin(["", "nan"]), df["acquisition"], df["llm_acquisition"])
    plan = pd.read_parquet(settings.SAMPLE_PLAN) if settings.SAMPLE_PLAN.exists() else pd.DataFrame(columns=["id", "pi"])
    pi = dict(zip(plan["id"], plan["pi"]))
    df["w_rating"] = rating_weights(df)
    df["w_ht"] = df["id"].map(lambda i: 1.0 / pi[i] if i in pi else 0.0)
    df["coded_llm"] = df["id"].isin(codes.index)
    df.to_parquet(settings.POSTS_CODED, index=False)
    settings.write_json(settings.EVALS / "propagation.json", report)
    n_rel = int(df["relevant"].sum())
    print(f"  labelled {len(df):,} posts; {n_rel:,} relevant customer experiences "
          f"({int(df['coded_llm'].sum()):,} by LLM, rest by model/rules)")
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from engine import embed, llm, settings
from engine.mlkit import kmeans, top_terms as _top_terms


LABEL_SYS = """You name clusters of customer posts about Indian home services for a product team studying repeat bookings
within 90 days. Be specific and concrete; name the behaviour, not a sentiment. Use only the evidence given."""


def _label_clusters(cards: list[dict]) -> dict:
    tx = settings.taxonomy()
    codes = "\n".join(f"{k}: {v['label']}" for k, v in tx["themes"].items())
    out = {}
    for i in range(0, len(cards), 5):
        chunk = cards[i:i + 5]
        prompt = (f"Theme codes:\n{codes}\n\nFor each cluster return name (<=8 words), summary (1 sentence), "
                  "maps_to (a theme code or NEW if none fits), controllable (yes|partial|no: can a customer-side product "
                  "fix it without discounts/pricing/professional management?).\nReturn JSON {\"clusters\": [{\"cluster\": n, "
                  "\"name\": \"\", \"summary\": \"\", \"maps_to\": \"\", \"controllable\": \"\"}]}\n\n" +
                  json.dumps(chunk, ensure_ascii=False))
        try:
            data = llm.complete_json(prompt, LABEL_SYS) or {}
            for c in data.get("clusters", []):
                out[int(c.get("cluster", -1))] = c
        except (llm.QuotaExhausted, llm.LLMUnavailable):
            break
        except Exception as e:
            print(f"   label batch failed: {str(e)[:120]}")
    return out


def run(k: int | None = None):
    k = k or settings.engine_cfg()["k_clusters"]
    df = pd.read_parquet(settings.POSTS_CODED)
    Z, ids = embed.load()
    pos = {i: n for n, i in enumerate(ids)}
    R = df[df["relevant"] & df["id"].isin(pos)].reset_index(drop=True)
    if len(R) < k * 5:
        k = max(4, len(R) // 25)
    X = Z[[pos[i] for i in R["id"]]]
    labels, centers = kmeans(X, k)
    R["cluster"] = labels
    dist = np.linalg.norm(X - centers[labels], axis=1)
    R["dist"] = dist
    docs = R.groupby("cluster")["full"].apply(lambda s: " ".join(s.str.slice(0, 400).head(3000))).sort_index()
    terms = _top_terms(docs.tolist())
    cards, rows = [], []
    for c in docs.index:
        g = R[R["cluster"] == c]
        ex = g.nsmallest(12, "dist")
        cards.append({"cluster": int(c), "size": int(len(g)), "top_terms": terms[list(docs.index).index(c)],
                      "examples": [t[:260] for t in ex["full"]]})
        rows.append({"cluster": int(c), "size": int(len(g)), "w_size": float(g["w_rating"].sum()),
                     "top_terms": terms[list(docs.index).index(c)],
                     "theme_mix": g["primary_theme"].value_counts(normalize=True).head(3).round(3).to_dict(),
                     "repeat_mix": g["repeat_status"].value_counts(normalize=True).head(4).round(3).to_dict(),
                     "source_mix": g["source"].value_counts(normalize=True).round(3).to_dict(),
                     "examples": [{"id": i, "text": t[:300], "url": u} for i, t, u in zip(ex["id"].head(6), ex["full"].head(6), ex["url"].head(6))]})
    labels = _label_clusters(cards) if llm.available() else {}
    for r in rows:
        lab = labels.get(r["cluster"], {})
        r["name"] = lab.get("name") or ", ".join(r["top_terms"][:4])
        r["summary"] = lab.get("summary", "")
        r["maps_to"] = lab.get("maps_to") or (max(r["theme_mix"], key=r["theme_mix"].get) if r["theme_mix"] else "T99_other")
        r["controllable"] = lab.get("controllable", "")
        r["labelled_by"] = "llm" if lab else "terms"
    R[["id", "cluster"]].to_parquet(settings.OUT / "post_cluster.parquet", index=False)
    unmet = _unmet(df)
    settings.write_json(settings.CLUSTERS_FILE, {"k": int(k), "n": int(len(R)), "clusters": sorted(rows, key=lambda r: -r["size"]),
                                                 "unmet": unmet})
    llm.flush_usage("themes")
    new = sum(1 for r in rows if str(r["maps_to"]).upper() == "NEW")
    print(f"  {k} clusters over {len(R):,} relevant posts ({new} flagged NEW vs taxonomy); {len(unmet)} unmet-need groups")


def _phrase_vectors(texts: list[str]) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(settings.engine_cfg()["embed_model"], device="cpu")
        return m.encode(["query: " + t for t in texts], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    except Exception:
        import hashlib
        D = 1024
        V = np.zeros((len(texts), D), np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                V[i, int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % D] += 1
        n = np.linalg.norm(V, axis=1, keepdims=True); n[n == 0] = 1
        return V / n


def _unmet(df: pd.DataFrame) -> list[dict]:
    if "llm_unmet_need" not in df:
        return []
    U = df[df["llm_unmet_need"].fillna("").str.len() > 3][["id", "llm_unmet_need", "w_ht", "w_rating", "category_final", "url"]].copy()
    if len(U) < 30:
        return []
    k = int(min(18, max(5, len(U) // 40)))
    phrases = U["llm_unmet_need"].str.lower().str.strip()
    uniq = phrases.drop_duplicates().tolist()
    V = _phrase_vectors(uniq)
    lab_u, _ = kmeans(V, k)
    g_of = dict(zip(uniq, lab_u))
    U["g"] = phrases.map(g_of)
    tops = _top_terms([" ".join(phrases[U["g"] == g]) for g in range(k)], 6)
    groups = []
    for g, sub in U.groupby("g"):
        top = tops[int(g)]
        groups.append({"group": int(g), "n": int(len(sub)), "share_of_coded": round(len(sub) / len(U), 3),
                       "ht_estimate": float(sub["w_ht"].sum()), "top_terms": top,
                       "top_categories": sub["category_final"].value_counts().head(3).to_dict(),
                       "examples": sub["llm_unmet_need"].value_counts().head(8).index.tolist(),
                       "ids": sub["id"].head(8).tolist()})
    groups.sort(key=lambda x: -x["n"])
    if llm.available():
        try:
            data = llm.complete_json("Name each group of unmet customer needs in <=8 words, customer-side. Return JSON "
                                     "{\"groups\": [{\"group\": n, \"name\": \"\"}]}\n" +
                                     json.dumps([{"group": g["group"], "examples": g["examples"]} for g in groups], ensure_ascii=False),
                                     LABEL_SYS) or {}
            names = {int(x["group"]): x.get("name", "") for x in data.get("groups", [])}
            for g in groups:
                g["name"] = names.get(g["group"]) or g["examples"][0]
        except Exception:
            pass
    for g in groups:
        g.setdefault("name", g["examples"][0] if g["examples"] else ", ".join(g["top_terms"][:3]))
    return groups
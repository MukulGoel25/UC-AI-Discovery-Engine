# UC Repeat Discovery Engine

AI discovery engine for the NextLeap Urban Company case: **why do customers book (or not book) another service within
90 days of a completed booking?** Free stack only: Gemini free tier, local embeddings, public sources.

Target volume: **≥ 1.5 lakh posts**. Expected with the default config: ~1.7–2.2 lakh (run `status` to see real numbers).

| Source | How | Expected volume |
|---|---|---|
| Play Store — Urban Company | google-play-scraper, en + hi, newest + most relevant | up to 90,000 (store has ~17.7 lakh) |
| Play Store — Snabbit, Pronto, NoBroker, Housejoy, Yes Madam, Justdial, Sulekha | same | ~35,000–40,000 |
| App Store — UC + 4 substitutes | public iTunes RSS (≤500 per sort) | ~3,000–4,000 |
| YouTube comments | Data API v3, 25 queries | ~25,000–50,000 |
| Reddit — 20 Indian city/household subs × 16 queries + full threads | Arctic Shift public archive (no login, no key) | ~15,000–40,000 |
| consumercomplaints.in, Voxya | polite crawler, robots.txt checked per URL | ~1,700 |
| UC shareholder letters + Q2 FY27 earnings call | NSE PDFs (company lens, not counted as customer voice) | ~100–300 paragraphs |
| Trustpilot, X, Quora, WhatsApp forwards | paste into `data/manual/` (Trustpilot's terms restrict scraping) | whatever you add |

Need more? Raise `max:` for Urban Company in `config/sources.yaml` (e.g. 150000) and rerun `collect --only playstore`.

## Run it (Windows PowerShell)

```powershell
cd C:\Users\AUW\Desktop\uc-discovery-engine
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass      # only if activation is blocked
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-embed.txt           # multilingual embeddings (Hindi/Hinglish); optional but recommended
copy .env.example .env                          # paste GEMINI_API_KEY and YOUTUBE_API_KEY (same keys as the INDmoney engine)

python pipeline.py probe                        # every source + the LLM + embeddings, tiny requests only
python pipeline.py collect                      # all sources (~1.5-3 h total; safe to rerun - it merges)
python pipeline.py status                       # check you're past 150,000
python pipeline.py process                      # clean -> embed -> extract -> propagate -> themes -> insights -> export
streamlit run app.py
```

Run one source at a time if you prefer: `python pipeline.py collect --only playstore` (also `appstore, youtube, reddit,
web, investor, manual`).

**If the Gemini daily quota runs out during `extract`:** everything is cached. Next day run
`python pipeline.py extract`, then `propagate`, `themes`, `insights`, `export`. Or add a free Groq key with
`LLM_PROVIDER=groq` to keep going the same day. Google retired Gemini 2.5 on 16 Oct 2026, so the old INDmoney model names
won't work — the defaults here are 3.x Flash-Lite/Flash; check your live limits at aistudio.google.com/rate-limit.

## Why it scales to 1.5 lakh on a free tier

1. **Every post** is cleaned, PII-scrubbed and rule-tagged (category, city, household, acquisition source, alternatives,
   triggers, expectations, return signals; English + Hindi + Hinglish lexicons in `config/taxonomy.yaml`).
2. **Every post** gets a multilingual embedding (local, free).
3. The LLM codes a **stratified sample** (default 8,000 posts, 20 per call ≈ 400 calls) with known inclusion
   probabilities, into a 20-field schema that answers all 8 discovery questions.
4. A classifier **propagates** those codes to every other post; its held-out agreement with the LLM is reported, and
   posts below the confidence bar stay "uncertain" instead of being guessed.

## How it handles the two biases in the brief

- **Negativity bias** — Play Store reviews are re-weighted to the app's public star histogram (everyone who rated, not
  just people who wrote). Every chart shows raw and bias-adjusted side by side.
- **Silent churners** — they leave no trace, so the engine reads the closest proxies: satisfied customers who still went
  elsewhere ("nothing went wrong"), posts where the next need went to someone else, and reviews of the apps people switch
  to (Snabbit, Pronto, NoBroker, Yes Madam ...). Shown in the *Bias & silent churn* tab.

## AI Evidence Log support

```powershell
python pipeline.py golden-sample --n 20          # evals/golden_set.csv + evals/golden_codebook.md
# label the gold_* columns BY HAND in Excel (don't look at model output first), save as CSV
python pipeline.py eval --tag v1                 # agreement + Cohen's kappa per field, failures -> evals/report.md
# tighten the prompt in engine/extract.py (SYSTEM) or the taxonomy, then:
python pipeline.py eval --fresh --tag v2         # re-codes the golden posts; history kept for a v1 -> v2 story
python pipeline.py theme-audit                   # spot-check propagated labels
```
`evals/corrections.md` is a template for the 2–3 places you rejected or corrected AI output.
Sources and volume: *Method & quality* tab, `data/out/clean_stats.json`, `data/out/llm_usage.json`.

## Deploy (Streamlit Community Cloud)

```powershell
python pipeline.py export                        # slim bundle in data/deploy/ (committed; raw data is git-ignored)
git init; git add .; git commit -m "UC discovery engine"; git branch -M main
git remote add origin https://github.com/<you>/uc-discovery-engine.git; git push -u origin main
```
On share.streamlit.io: New app → repo → `app.py` → Advanced settings → Secrets: `GEMINI_API_KEY = "..."`.

## Preview without any keys
`python pipeline.py demo` then `python pipeline.py process` builds synthetic data (flagged DEMO everywhere).
`python pipeline.py demo-clear` removes it. `collect` clears demo data automatically.

## Files
```
config/sources.yaml     every source, query, cap
config/taxonomy.yaml    lexicons, 24 root-cause themes, metric tree N1-N5, the 8 questions
engine/collect/*        one collector per source
engine/clean.py         dedupe, PII scrub, language, rule tags
engine/embed.py         multilingual embeddings (TF-IDF fallback)
engine/extract.py       stratified sample + LLM coding prompt (edit SYSTEM here)
engine/propagate.py     labels -> all posts, bias weights
engine/themes.py        emergent clusters + unmet-need groups
engine/insights.py      per-question answers (citation-checked), metric tree, opportunity scores
engine/evals.py         golden set, agreement, audits
app.py                  the dashboard
docs/METHOD.md          one-slide explanation + Evidence Log skeleton
```

# Method

## One-slide explanation (for the deck)

**Title:** An engine that read ~1.5 lakh public posts to find why UC customers don't book again — even when nothing went wrong

**Flow (left to right):**
Collect (7 public sources) → Clean & rule-tag every post → Embed every post (multilingual) → LLM-codes a stratified
sample (20-field schema) → Classifier propagates labels to all posts → Bias correction → Clusters + unmet needs →
Answers per question with citations → Ranked opportunities

**Three things that make it more than review summarisation:**
1. Quantifies: every theme has reach, lift (non-returners vs returners), confidence interval and evidence strength.
2. Corrects bias: reviews re-weighted to the public star histogram; silent churn read through proxies (satisfied
   customers who still went elsewhere, next need handled by someone else, substitute-app reviews).
3. Checks itself: uncited claims are dropped; golden set of 20 hand-labelled posts; held-out propagation accuracy.

## Metric decomposition used by the engine

P(another completed booking within 90 days of the anchor) =
- **N1** a new need arises within 90 days (same category cadence + any other category)
- × **N2** UC is recalled and known to cover that need
- × **N3** UC is chosen over alternatives (same pro direct, local/society, DIY, in-house help, other apps)
- × **N4** the booking goes through (slot, preferred professional)
- × **N5** it completes validly (no redo, warranty claim or refund — those don't count)

Customer-side levers (within the brief): N1 (noticing what's due), N2 (recall, category awareness), N3 partly (trust,
continuity), N4 partly (planning ahead). Outside the brief: pricing, discounts, memberships, professional pay/management.

How each node can be measured from the customer side: N1 "Has your home needed any service since?"; N2 unaided recall
+ "Did you know UC does X?"; N3 "Who did it instead and why?"; N4 slot / preferred-pro availability mentions; N5 redo /
refund mentions.

## AI Evidence Log skeleton

1. **Sources and volume** — table from the *Method & quality* tab (collected → cleaned → in scope → LLM-coded →
   relevant), date range, language mix, LLM calls/tokens from `data/out/llm_usage.json`.
2. **Golden set** — 20 posts labelled by hand (`evals/golden_set.csv`), agreement and Cohen's kappa per field
   (`evals/report.md`), and the failure list with your explanation of each failure type.
3. **Corrections** — 2–3 entries from `evals/corrections.md`. Good candidates: a theme the LLM over-assigned, a
   cluster you renamed or merged, a finding that collapsed after bias adjustment, or a prompt rule you tightened (v1 → v2).
4. **Limits** — public posts are not a random sample of customers; reviews are weighted only by stars; Reddit skews
   metro/English; no access to UC's own booking data, so 90-day timing is self-reported.

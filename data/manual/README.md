Drop hand-collected posts here (only from sources you're allowed to copy from):

- `trustpilot.csv`, `twitter.csv`, `quora.csv` ... with a `text` column and optional `url, rating, date, title, target, family`
- `*.txt` files: one post per paragraph (blank line between posts)
- `investor/*.pdf`: Urban Company shareholder letters / earnings-call transcripts if the NSE download is blocked

Then run: `python pipeline.py collect --only manual,investor` and `python pipeline.py process`

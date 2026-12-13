from __future__ import annotations

import re
from pathlib import Path

from engine import settings
from engine.collect.common import get, item


def _paras(pdf: Path) -> list[str]:
    from pypdf import PdfReader
    text = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    text = re.sub(r"[ \t]+", " ", text)
    blocks = re.split(r"\n\s*\n|(?<=[.?!])\n(?=[A-Z])", text)
    out, buf = [], ""
    for b in blocks:
        b = " ".join(b.split())
        buf = (buf + " " + b).strip()
        if len(buf) > 280:
            out.append(buf); buf = ""
    if buf:
        out.append(buf)
    return out


def collect(cfg: dict) -> list[dict]:
    ic = cfg["investor"]
    folder = settings.MANUAL / "investor"
    for url in ic.get("urls", []):
        dest = folder / url.rsplit("/", 1)[-1]
        if dest.exists():
            continue
        r = get(url, headers={"Referer": "https://www.nseindia.com/"})
        if r is not None and r.status_code == 200 and r.content[:4] == b"%PDF":
            dest.write_bytes(r.content)
            print(f"  downloaded {dest.name}")
        else:
            print(f"  ! blocked: {url}\n    -> open it in a browser and save the PDF into data/manual/investor/")
    kw = re.compile("|".join(re.escape(k) for k in ic.get("keywords", [])), re.I)
    out = []
    for pdf in sorted(folder.glob("*.pdf")):
        try:
            paras = _paras(pdf)
        except Exception as e:
            print(f"  ! could not read {pdf.name}: {e}")
            continue
        keep = [p for p in paras if kw.search(p)]
        for i, p in enumerate(keep):
            out.append(item("investor", "company", p, uid=f"{pdf.name}#{i}", title=pdf.stem, target="uc",
                            url="https://investorrelations.urbancompany.com/", meta={"doc": pdf.name}))
        print(f"  {pdf.name}: {len(keep)}/{len(paras)} paragraphs kept")
    return out

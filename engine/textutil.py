from __future__ import annotations

import hashlib
import re
from functools import lru_cache

PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
HANDLE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,}")
URL = re.compile(r"https?://\S+")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH = re.compile(r"\b(hai|nahi|nahin|kya|bahut|accha|acha|kuch|aur|lekin|wala|wali|bhai|bhaiya|didi|kar|karo|kiya|mera|meri|humne|hum|bhi|toh|sirf|abhi|paisa|paise|kharab|bekar|bakwas)\b", re.I)


def scrub(text: str) -> str:
    text = URL.sub("[link]", text)
    text = EMAIL.sub("[email]", text)
    text = PHONE.sub("[phone]", text)
    text = HANDLE.sub("@user", text)
    return re.sub(r"\s+", " ", text).strip()


def lang_of(text: str) -> str:
    if not text:
        return "na"
    if len(DEVANAGARI.findall(text)) > 0.2 * max(1, len(text.replace(" ", ""))):
        return "hi"
    if len(HINGLISH.findall(text)) >= 2:
        return "hinglish"
    return "en"


def norm_key(text: str) -> str:
    t = re.sub(r"[^a-z0-9\u0900-\u097F ]", "", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def compile_lex(terms: tuple) -> re.Pattern:
    parts = [f"(?:{t})" for t in terms if t]
    return re.compile(r"(?<![\w])(?:" + "|".join(parts) + r")(?![\w])", re.I)


def match_groups(text: str, lexicon: dict) -> list[str]:
    hits = []
    for key, terms in (lexicon or {}).items():
        if terms and compile_lex(tuple(terms)).search(text):
            hits.append(key)
    return hits


def first_group(text: str, lexicon: dict) -> str | None:
    best, pos = None, 10 ** 9
    for key, terms in (lexicon or {}).items():
        m = compile_lex(tuple(terms)).search(text) if terms else None
        if m and m.start() < pos:
            best, pos = key, m.start()
    return best

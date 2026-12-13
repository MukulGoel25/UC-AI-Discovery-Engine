from __future__ import annotations

import json
import re
import time

import requests

from engine import settings

DEFAULT_GEMINI = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash"


class QuotaExhausted(Exception):
    pass


class LLMUnavailable(Exception):
    pass


def provider() -> str:
    p = settings.env("LLM_PROVIDER", "").lower()
    if p:
        return p
    if settings.env("GEMINI_API_KEY"):
        return "gemini"
    if settings.env("GROQ_API_KEY"):
        return "groq"
    return "offline"


def available() -> bool:
    return provider() != "offline"


def model_name() -> str:
    p = provider()
    if p == "gemini":
        return _Gemini.get().model
    if p == "groq":
        return settings.env("GROQ_MODEL", "llama-3.3-70b-versatile")
    if p == "ollama":
        return settings.env("OLLAMA_MODEL", "qwen2.5:7b")
    return "offline"


_usage = {"calls": 0, "errors": 0, "in_chars": 0, "out_chars": 0}


def _log(prompt: str, out: str, ok: bool = True):
    _usage["calls"] += 1
    _usage["in_chars"] += len(prompt)
    _usage["out_chars"] += len(out or "")
    if not ok:
        _usage["errors"] += 1


def flush_usage(stage: str):
    prev = settings.read_json(settings.USAGE_FILE, {}) or {}
    st = prev.get(stage, {"calls": 0, "errors": 0, "in_chars": 0, "out_chars": 0})
    for k in ("calls", "errors", "in_chars", "out_chars"):
        st[k] = st.get(k, 0) + _usage.get(k, 0)
    st["provider"], st["model"] = provider(), model_name()
    prev[stage] = st
    settings.write_json(settings.USAGE_FILE, prev)
    for k in _usage:
        _usage[k] = 0


class _Throttle:
    def __init__(self, rpm: int):
        self.gap = 60.0 / max(1, rpm)
        self.last = 0.0

    def wait(self):
        d = time.time() - self.last
        if d < self.gap:
            time.sleep(self.gap - d)
        self.last = time.time()


class _Gemini:
    _inst = None

    def __init__(self):
        from google import genai
        self.client = genai.Client(api_key=settings.env("GEMINI_API_KEY"))
        self.models = [m.strip() for m in settings.env("GEMINI_MODELS", DEFAULT_GEMINI).split(",") if m.strip()]
        self.i = 0
        self.dead: set[str] = set()
        self.throttle = _Throttle(int(settings.env("GEMINI_RPM", "12")))

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    @property
    def model(self):
        return self.models[self.i % len(self.models)]

    def _rotate(self, why: str) -> bool:
        for step in range(1, len(self.models) + 1):
            j = (self.i + step) % len(self.models)
            if self.models[j] not in self.dead:
                if j != self.i % len(self.models):
                    print(f"   {why} on {self.model} -> switching to {self.models[j]}")
                self.i = j
                return True
        return False

    def call(self, prompt: str, system: str, json_mode: bool, max_tokens: int) -> str:
        from google.genai import types
        cfg = types.GenerateContentConfig(
            system_instruction=system or None, temperature=0.1, max_output_tokens=max_tokens,
            response_mime_type="application/json" if json_mode else "text/plain")
        busy = 0
        for attempt in range(12):
            if self.model in self.dead and not self._rotate("retired"):
                raise QuotaExhausted("all Gemini models used up for today")
            self.throttle.wait()
            try:
                r = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                return r.text or ""
            except Exception as e:
                msg = str(e)
                low = msg.lower()
                if "404" in msg or "not found" in low:
                    self.dead.add(self.model)
                    if not self._rotate("model not available"):
                        raise LLMUnavailable(msg) from e
                    continue
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if re.search(r"per.?day|PerDay|daily|RequestsPerDay", msg, re.I):
                        self.dead.add(self.model)
                        if not self._rotate("daily quota used"):
                            raise QuotaExhausted(msg) from e
                        continue
                    m = re.search(r"retry in ([\d.]+)s|retryDelay['\": ]+(\d+)", msg)
                    wait = float(next(g for g in m.groups() if g)) + 1 if m else 20 * (attempt + 1)
                    print(f"   rate limited, waiting {wait:.0f}s")
                    time.sleep(min(wait, 120))
                    continue
                if "503" in msg or "unavailable" in low or "overloaded" in low or "high demand" in low:
                    busy += 1
                    if busy <= 3:
                        time.sleep((10, 25, 45)[busy - 1])
                        continue
                    busy = 0
                    if len(self.models) - len(self.dead) > 1:
                        self._rotate("model busy (503)")
                    else:
                        time.sleep(60)
                    continue
                if attempt < 4:
                    time.sleep(4 * (attempt + 1))
                    continue
                raise
        raise LLMUnavailable("Gemini kept failing for this batch")


def _groq(prompt, system, json_mode, max_tokens):
    th = getattr(_groq, "th", None) or _Throttle(int(settings.env("GROQ_RPM", "25")))
    _groq.th = th
    body = {"model": settings.env("GROQ_MODEL", "llama-3.3-70b-versatile"), "temperature": 0.1,
            "max_tokens": max_tokens,
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for attempt in range(6):
        th.wait()
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=body, timeout=120,
                          headers={"Authorization": f"Bearer {settings.env('GROQ_API_KEY')}"})
        if r.status_code == 429:
            if "per day" in r.text.lower() or "tokens per day" in r.text.lower():
                raise QuotaExhausted(r.text[:200])
            time.sleep(float(r.headers.get("retry-after", 15)) + 1)
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise QuotaExhausted("groq 429")


def _ollama(prompt, system, json_mode, max_tokens):
    body = {"model": settings.env("OLLAMA_MODEL", "qwen2.5:7b"), "prompt": prompt, "system": system or "",
            "stream": False, "options": {"temperature": 0.1, "num_predict": max_tokens}}
    if json_mode:
        body["format"] = "json"
    r = requests.post(settings.env("OLLAMA_URL", "http://localhost:11434") + "/api/generate", json=body, timeout=600)
    r.raise_for_status()
    return r.json().get("response", "")


def complete(prompt: str, system: str = "", json_mode: bool = False, max_tokens: int = 4096) -> str:
    p = provider()
    if p == "offline":
        raise LLMUnavailable("no LLM key configured")
    try:
        if p == "gemini":
            out = _Gemini.get().call(prompt, system, json_mode, max_tokens)
        elif p == "groq":
            out = _groq(prompt, system, json_mode, max_tokens)
        elif p == "ollama":
            out = _ollama(prompt, system, json_mode, max_tokens)
        else:
            raise LLMUnavailable(f"unknown provider {p}")
        _log(prompt, out)
        return out
    except (QuotaExhausted, LLMUnavailable):
        _log(prompt, "", ok=False)
        raise


def parse_json(text: str):
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
    return None


def complete_json(prompt: str, system: str = "", max_tokens: int = 8192):
    out = complete(prompt, system, json_mode=True, max_tokens=max_tokens)
    data = parse_json(out)
    if data is None:
        out = complete(prompt + "\n\nReturn ONLY valid JSON. No prose.", system, json_mode=True, max_tokens=max_tokens)
        data = parse_json(out)
    return data
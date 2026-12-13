from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
MANUAL = DATA / "manual"
CLEAN = DATA / "clean"
EMB = DATA / "emb"
CODED = DATA / "coded"
OUT = DATA / "out"
DEPLOY = DATA / "deploy"
EVALS = ROOT / "evals"

POSTS_CLEAN = CLEAN / "posts.parquet"
POSTS_CODED = CODED / "posts_coded.parquet"
LLM_CODES = CODED / "llm_codes.jsonl"
SAMPLE_PLAN = CODED / "sample_plan.parquet"
EMB_FILE = EMB / "embeddings.npy"
EMB_IDS = EMB / "ids.json"
EMB_META = EMB / "meta.json"
CLUSTERS_FILE = OUT / "clusters.json"
INSIGHTS_FILE = OUT / "insights.json"
USAGE_FILE = OUT / "llm_usage.json"
DEMO_FLAG = DATA / "DEMO"

for _d in (RAW, MANUAL, MANUAL / "investor", CLEAN, EMB, CODED, OUT, DEPLOY, EVALS):
    _d.mkdir(parents=True, exist_ok=True)

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass


def env(key: str, default: str = "") -> str:
    v = os.environ.get(key)
    if v:
        return v
    try:
        import streamlit as st
        return str(st.secrets.get(key, default))
    except Exception:
        return default


@lru_cache
def sources_cfg() -> dict:
    return yaml.safe_load((CONFIG / "sources.yaml").read_text(encoding="utf-8"))


@lru_cache
def taxonomy() -> dict:
    return yaml.safe_load((CONFIG / "taxonomy.yaml").read_text(encoding="utf-8"))


def engine_cfg() -> dict:
    return {
        "llm_budget": int(env("LLM_SAMPLE_BUDGET", "8000")),
        "batch_size": int(env("LLM_BATCH_SIZE", "20")),
        "k_clusters": int(env("K_CLUSTERS", "40")),
        "min_conf": float(env("PROPAGATE_MIN_CONF", "0.55")),
        "embed_model": env("EMBED_MODEL", "intfloat/multilingual-e5-small"),
    }


def is_demo() -> bool:
    return DEMO_FLAG.exists()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def write_jsonl(path: Path, rows, mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))

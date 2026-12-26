"""Paths and settings. Everything environment-specific is read here and nowhere else."""
from __future__ import annotations

import os
from pathlib import Path

# RAGAS and MLflow report usage to their makers unless told not to. Set before either is imported.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

ROOT = Path(os.environ.get("RECIPE_RAG_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EVAL = DATA / "eval"
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"

RECIPES = PROCESSED / "recipes.parquet"
EMBEDDINGS = PROCESSED / "embeddings.npy"
FDC_FOODS = PROCESSED / "fdc_foods.parquet"
MANIFEST = PROCESSED / "manifest.json"
QUESTIONS = EVAL / "questions.jsonl"
ANSWERS = RESULTS / "answers.jsonl"
SCORES = RESULTS / "scores.parquet"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Gemini by default, through its OpenAI-compatible endpoint. Any other compatible endpoint works too.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
GEN_MODEL = os.environ.get("GEN_MODEL", "")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "")

LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "90"))
LLM_CALLS_PER_MINUTE = float(os.environ.get("LLM_CALLS_PER_MINUTE", "0"))  # 0 means no pacing
LLM_ATTEMPTS = int(os.environ.get("LLM_ATTEMPTS", "8"))  # lower it for the public app: visitors should not wait

SEED = 20261227
HIGH_PROTEIN_G = 25.0  # per serving; the operational meaning of "high-protein" in this study
NUTRITION_TOLERANCE = 0.25  # a stated value passes if within 25% of the USDA-computed one
MIN_NUTRITION_COVERAGE = 0.8  # share of ingredient lines that must resolve to grams of a USDA food

# Hugging Face's Xet transfer needs extra hosts that locked-down networks block; plain HTTPS works everywhere.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def llm_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or ""

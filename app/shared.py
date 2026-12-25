"""Logic used by both the Streamlit app and the API. Must not import streamlit."""
from __future__ import annotations

import math
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from recipe_rag import config
from recipe_rag.checks import score, source_recipe
from recipe_rag.food_terms import mentions_equipment
from recipe_rag.llm import PRICES
from recipe_rag.pipeline import CANDIDATES, K
from recipe_rag.retrieval import embed_documents, index, rerank
from recipe_rag.schema import Answer, Constraints, Option, Recipe, RunRecord

MAX_QUESTION = 300
MAX_FOOD_TEXT = 120

CHECK_LABELS = {
    "valid": "Gives a usable answer",
    "time": "Within the time limit",
    "have": "Uses your ingredients",
    "exclude": "Leaves out what you avoid",
    "diet": "Fits the diet",
    "targets": "Meets the protein and calorie targets",
    "grounded": "Recipe facts copied correctly",
    "kcal_ok": "Calories within 25% of USDA",
    "protein_ok": "Protein within 25% of USDA",
}
LICENSE_URLS = {
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
}


class DailyCap:
    """Hard daily limit on paid calls, shared by the app and the API through a small file.

    The file survives a process restart, not a rebuilt host, so the provider's own spending limit is the last line.
    """

    def __init__(self, limit: int | None = None, path: Path | None = None):
        self.limit = int(os.environ.get("DAILY_LLM_CALLS", "100")) if limit is None else limit
        self.path = path or config.CACHE / "daily_llm_calls.db"

    def take(self) -> bool:
        """Reserve one call before it is made. If the count cannot be read or written, no call is allowed."""
        today = datetime.now(UTC).date().isoformat()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS calls (day TEXT PRIMARY KEY, n INTEGER NOT NULL)")
                db.execute("INSERT OR IGNORE INTO calls VALUES (?, 0)", (today,))
                return db.execute("UPDATE calls SET n = n + 1 WHERE day = ? AND n < ?", (today, self.limit)).rowcount == 1
        except (sqlite3.Error, OSError):
            return False


@lru_cache(maxsize=1)
def _saved() -> tuple[list[RunRecord], np.ndarray]:
    """Answers the full setup gave in the study, with their question vectors. Empty before the first run."""
    if not config.ANSWERS.exists():
        return [], np.zeros((0, 384))
    rows = (RunRecord.model_validate_json(x) for x in config.ANSWERS.read_text().splitlines() if x.strip())
    best = {r.qid: r for r in rows if r.arm == "rag_full" and r.answer and r.answer.options}
    recs = list(best.values())  # models are saved in name order, so the last one per question wins
    return recs, embed_documents([r.question for r in recs]) if recs else np.zeros((0, 384))


def saved_example(question: str) -> RunRecord | None:
    """The saved answer to the most similar study question. Costs nothing."""
    recs, vectors = _saved()
    if not recs:
        return None
    return recs[int(np.argmax(vectors.astype(np.float32) @ embed_documents([question])[0].astype(np.float32)))]


def llm_problem() -> str | None:
    """Why written answers are off, or None if they can run."""
    if not config.llm_api_key():
        return "GEMINI_API_KEY is not set."
    if not config.GEN_MODEL:
        return "GEN_MODEL is not set."
    if config.GEN_MODEL not in PRICES:  # llm.cost raises, but only after the call has been paid for
        return f"{config.GEN_MODEL} has no entry in prices.json."
    return None


def retrieve(question: str, constraints: Constraints, k: int = K) -> list[Recipe]:
    return rerank(question, index().search(question, max(CANDIDATES, k), constraints), k, constraints)


def as_option(r: Recipe) -> Option:
    return Option(title=r.title, recipe_id=r.id, ingredients=r.ingredients, servings=r.servings or 0,
                  total_minutes=r.total_minutes, calories_kcal=r.kcal, protein_g=r.protein_g, why="")


def source_of(option: Option) -> Recipe | None:
    return source_recipe(option, index().get)


def clean(row: dict) -> dict:
    """NaN is not valid JSON, and it means "no value" everywhere in the scores."""
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}


def score_record(rec: RunRecord, constraints: Constraints) -> dict:
    return clean(score(rec, constraints, index().get))


def option_checks(option: Option, rec: RunRecord, constraints: Constraints) -> list[tuple[str, bool | None]]:
    """The study's code checks applied to one option. None means the check cannot be made."""
    row = score_record(rec.model_copy(update={"answer": Answer(options=[option])}), constraints)
    out = [(CHECK_LABELS[k], row[k]) for k in ("time", "have", "exclude", "diet", "targets", "grounded", "kcal_ok", "protein_ok")
           if row[k] is not None or (k == "targets" and (constraints.min_protein_g or constraints.max_calories))]
    if constraints.equipment:
        src = source_of(option)
        out.append((f"Recipe text mentions: {constraints.equipment}",
                    mentions_equipment(f"{src.title} {src.instructions}", constraints.equipment) if src else None))
    return out


def recipe_checks(r: Recipe, constraints: Constraints) -> list[tuple[str, bool | None]]:
    """Checks for a recipe shown as indexed. Copying checks are left out: they pass by construction."""
    rec = RunRecord(qid="", question="", arm="rag_full", model="", answer=None, retrieved_ids=[r.id])
    skip = {CHECK_LABELS[k] for k in ("grounded", "kcal_ok", "protein_ok")}
    return [c for c in option_checks(as_option(r), rec, constraints) if c[0] not in skip]

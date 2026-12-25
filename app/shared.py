"""Logic used by both the Streamlit app and the API. Must not import streamlit."""
from __future__ import annotations

import math
import os
import threading
from datetime import UTC, datetime

from recipe_rag import config
from recipe_rag.checks import score, source_recipe
from recipe_rag.food_terms import mentions_equipment
from recipe_rag.llm import PRICES
from recipe_rag.pipeline import CANDIDATES, K
from recipe_rag.retrieval import index, rerank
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
    """Process-wide limit on paid calls. Resets at midnight UTC and on restart."""

    def __init__(self, limit: int | None = None):
        self.limit = int(os.environ.get("DAILY_LLM_CALLS", "200")) if limit is None else limit
        self._lock = threading.Lock()
        self._day, self._used = "", 0

    def take(self) -> bool:
        today = datetime.now(UTC).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True


def llm_problem() -> str | None:
    """Why written answers are off, or None if they can run."""
    if not config.llm_api_key():
        return "LLM_API_KEY is not set."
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

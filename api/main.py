"""HTTP API. Run from the repo root: uvicorn api.main:app"""
from __future__ import annotations

import json
import logging
import os
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import AfterValidator, BaseModel, Field, StringConstraints

os.environ.setdefault("LLM_ATTEMPTS", "2")  # read when recipe_rag.config is imported below

from app.shared import MAX_QUESTION, DailyCap, llm_problem, retrieve, saved_example, score_record, source_of
from recipe_rag import config
from recipe_rag.food_terms import EQUIPMENT
from recipe_rag.pipeline import answer, parse_constraints
from recipe_rag.schema import Answer, Arm, Constraints, Recipe

app = FastAPI(title="Recipe assistant", description="Grounded recipe answers, scored by code. See /docs for the parameters.")
cap = DailyCap()


def known_equipment(name: str | None) -> str | None:
    if name is not None and name not in EQUIPMENT:
        raise ValueError(f"equipment must be one of: {', '.join(EQUIPMENT)}")
    return name


# Constraints go into the prompt, so they are bounded like the question is.
Food = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1, max_length=40)]
Foods = Annotated[list[Food], Field(max_length=8)]
Equipment = Annotated[str | None, AfterValidator(known_equipment)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]


class Limits(BaseModel):
    have: Foods = []
    exclude: Foods = []
    max_minutes: int | None = Field(None, gt=0)
    equipment: Equipment = None
    diet: Literal["vegetarian", "vegan"] | None = None
    min_protein_g: float | None = Field(None, gt=0)
    max_calories: float | None = Field(None, gt=0)


class AskRequest(BaseModel):
    question: Question
    arm: Arm = "rag_full"
    constraints: Limits | None = Field(None, description="read from the question when left out")


class AskResponse(BaseModel):
    answer: Answer | None
    error: str | None
    arm: Arm
    model: str
    constraints: Constraints
    checks: dict[str, bool | int | float | None]
    sources: list[Recipe]
    cost_usd: float
    latency_s: float


def require_index() -> None:
    if not all(p.exists() for p in (config.RECIPES, config.EMBEDDINGS, config.FDC_FOODS)):
        raise HTTPException(503, "The recipe index has not been built. Run: python -m recipe_rag.corpus build")


@app.get("/health")
def health() -> dict:
    manifest = json.loads(config.MANIFEST.read_text()) if config.MANIFEST.exists() else {}
    return {"status": "ok" if manifest else "no index", "index_version": manifest.get("index_version"),
            "recipes": manifest.get("recipes", 0), "llm_configured": llm_problem() is None}


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    if problem := llm_problem():
        raise HTTPException(503, f"Written answers are off: {problem} GET /recipes/search works without a model.")
    require_index()
    if not cap.take():
        saved = saved_example(body.question)
        raise HTTPException(429, {"message": "Daily limit for written answers reached. It resets at midnight UTC.",
                                  "saved_example": saved.model_dump() if saved else None})
    given = Constraints(**body.constraints.model_dump()) if body.constraints else None
    try:
        rec = answer(body.question, body.arm, constraints=given)
    except Exception as e:
        logging.exception("answer failed")
        raise HTTPException(502, "The language model did not respond.") from e
    used = given or parse_constraints(body.question)
    skip = {"qid", "arm", "model", "cost_usd", "latency_s"}
    checks = {k: v for k, v in score_record(rec, used).items() if k not in skip}
    return AskResponse(answer=rec.answer, error=rec.error, arm=rec.arm, model=rec.model, constraints=used, checks=checks,
                       sources=cited(rec.answer), cost_usd=rec.cost_usd, latency_s=rec.latency_s)


def cited(result: Answer | None) -> list[Recipe]:
    """Source recipes with their links and licenses, which any reuse has to credit."""
    found = [source_of(o) for o in result.options] if result else []
    return [r for r in found if r]


@app.get("/recipes/search")
def search(
    q: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION)],
    have: Annotated[Foods, Query()] = [],  # noqa: B006
    exclude: Annotated[Foods, Query()] = [],  # noqa: B006
    max_minutes: Annotated[int | None, Query(gt=0)] = None,
    equipment: Annotated[Equipment, Query()] = None,
    diet: Literal["vegetarian", "vegan"] | None = None,
    min_protein_g: Annotated[float | None, Query(gt=0)] = None,
    max_calories: Annotated[float | None, Query(gt=0)] = None,
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> list[Recipe]:
    """Ranked recipes. If few qualify, equipment, nutrition and ingredients to use are relaxed; time, diet and exclusions are not."""
    require_index()
    return retrieve(q, Constraints(have=have, exclude=exclude, max_minutes=max_minutes, equipment=equipment, diet=diet,
                                   min_protein_g=min_protein_g, max_calories=max_calories), limit)


@app.get("/results")
def results() -> dict:
    path = config.RESULTS / "summary.json"
    if not path.exists():
        raise HTTPException(404, "No results yet. Run the experiment and the report first.")
    return json.loads(path.read_text())

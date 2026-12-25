"""Typed contracts shared by the pipeline, the evaluator, the API and the app."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Arm = Literal["plain", "rag", "rag_usda", "rag_rerank", "rag_full"]
ARMS: tuple[Arm, ...] = ("plain", "rag", "rag_usda", "rag_rerank", "rag_full")
ARM_LABELS = {
    "plain": "Plain LLM",
    "rag": "Basic RAG",
    "rag_usda": "RAG + USDA lookup",
    "rag_rerank": "RAG + reranker",
    "rag_full": "RAG + filters + reranker + USDA",
}


class Constraints(BaseModel):
    """What the user asked for. Gold values come from the test set; the app infers or takes sliders."""

    have: list[str] = Field(default_factory=list, description="ingredients the user has and wants used")
    exclude: list[str] = Field(default_factory=list, description="ingredients that must not appear")
    max_minutes: int | None = None
    equipment: str | None = None
    diet: Literal["vegetarian", "vegan"] | None = None
    min_protein_g: float | None = None
    max_calories: float | None = None
    meal: str | None = None


class Recipe(BaseModel):
    id: str
    title: str
    ingredients: list[str]
    instructions: str = ""
    total_minutes: int | None = None
    servings: float | None = None
    source: str = ""
    url: str = ""
    license: str = ""
    kcal: float | None = None
    protein_g: float | None = None
    nutrition_coverage: float = 0.0


class Option(BaseModel):
    """One suggested recipe. Same shape for every arm, so the same checks apply to every arm."""

    title: str
    recipe_id: str | None = Field(None, description="id of the supplied recipe, or null if none was supplied")
    ingredients: list[str] = Field(description="full ingredient list with quantities")
    servings: float
    total_minutes: int | None
    calories_kcal: float | None = Field(description="per serving")
    protein_g: float | None = Field(description="per serving")
    why: str = Field(description="one or two sentences: how this meets the request, and any gap")


class Answer(BaseModel):
    options: list[Option]
    caveat: str | None = Field(
        None, description="what could not be satisfied, stated plainly; null if everything was satisfied"
    )


class RunRecord(BaseModel):
    """One (question, arm, model) cell. A line of results/answers.jsonl."""

    qid: str
    question: str
    arm: Arm
    model: str
    answer: Answer | None
    error: str | None = None
    retrieved_ids: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    index_version: str = ""

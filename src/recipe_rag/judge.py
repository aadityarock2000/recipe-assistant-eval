"""LLM judge for the one thing code cannot check: would this answer serve the person who asked?

Its raw pass rate is never reported alone. It is corrected with TPR and TNR measured on human labels.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .llm import complete
from .schema import RunRecord

RUBRIC = """Would a sensible home cook who asked this be well served by the answer as a whole?

PASS only if all of these hold:
1. The dishes suit the request: right kind of meal, and the named equipment can really make them.
2. The explanations are true. Nothing in "why" contradicts the ingredients, time or nutrition shown.
3. Anything the answer could not satisfy is admitted in "why" or the caveat.
4. The food makes sense: quantities and time are plausible, and suggested changes would work.

FAIL if any one of them is broken. Do not reward length or a friendly tone.
Judge what is written. You are not told which system wrote it."""


class Verdict(BaseModel):
    critique: str = Field(description="two or three sentences naming the decisive evidence, before the verdict")
    passed: bool


def show(rec: RunRecord) -> str:
    """The answer as people and the judge both see it. Recipe ids are dropped: they reveal the arm."""
    if rec.answer is None or not rec.answer.options:
        note = rec.answer.caveat if rec.answer and rec.answer.caveat else "none"
        return f"(no recipes suggested)\nCaveat: {note}"
    parts = []
    for i, o in enumerate(rec.answer.options, 1):
        kcal = "not given" if o.calories_kcal is None else f"{o.calories_kcal:.0f} kcal"
        protein = "not given" if o.protein_g is None else f"{o.protein_g:.0f} g protein"
        parts.append(f"{i}. {o.title}\n   Time: {o.total_minutes} min. Serves {o.servings:g}. Per serving: {kcal}, {protein}\n"
                     f"   Ingredients: {'; '.join(o.ingredients)}\n   Why: {o.why}")
    return "\n".join(parts) + f"\nCaveat: {rec.answer.caveat or 'none'}"


def judge(rec: RunRecord, model: str) -> tuple[Verdict | None, float]:
    r = complete(model, RUBRIC, f"REQUEST\n{rec.question}\n\nANSWER\n{show(rec)}", Verdict)
    return r.parsed, r.cost_usd

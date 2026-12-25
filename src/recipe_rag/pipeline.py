"""The assistant as a LangGraph graph. Each experimental arm is a different path through one graph.

    parse -> [retrieve -> (rerank) -> (nutrition)] -> generate
"""
from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import config
from .food_terms import EQUIPMENT, GROUPS, SYNONYMS
from .llm import complete
from .nutrition import ALIASES, tokens
from .retrieval import index, rerank
from .schema import Answer, Arm, Constraints, Recipe, RunRecord
from .units import parse_human_minutes

K = 5  # recipes shown to the model, the same in every RAG arm
CANDIDATES = 30  # pool handed to the reranker

SYSTEM = """You are a recipe assistant. Suggest up to 3 recipes that fit the user's request.

Rules:
- Honour every limit in the request: ingredients to use, ingredients to avoid, time, equipment, diet, nutrition.
- Report total time as prep plus cooking, in minutes, and calories and protein per serving.
- List every ingredient with its quantity.
- If you cannot satisfy part of the request, say so in "caveat". Never hide a mismatch.
- Suggest fewer than 3 recipes rather than include one that does not fit."""
GROUNDED = """
- Use ONLY the recipes supplied below. Copy title, id, ingredients, servings and time from them exactly.
- If a recipe needs changing to fit, say what to change in "why" and keep the copied fields unchanged."""
USE_USDA = """
- Calories and protein marked "USDA" were computed from the ingredients. Copy them; do not estimate your own.
  If they are "unavailable", return null."""
ESTIMATE = "\n- Estimate calories and protein per serving from the ingredients and quantities."


class State(TypedDict, total=False):
    question: str
    arm: Arm
    model: str
    given: Constraints | None
    constraints: Constraints
    recipes: list[Recipe]
    show_usda: bool
    record: RunRecord
    use_cache: bool


# Foods people name that the USDA alias table lacks, plus the group names used for exclusions.
_FOODS = {tuple(tokens(x)): x for x in [
    *ALIASES, *GROUPS, *SYNONYMS, "asparagus", "beans", "beet", "berries", "brussels sprout", "coconut", "cod", "crab", "duck", "fish",
    "green bean", "kimchi", "lamb", "leek", "lettuce", "mango", "nuts", "okra", "olive", "orzo", "pear", "pineapple", "pumpkin",
    "raspberry", "sesame", "soy", "squash", "steak", "turkey", "veal"]}
_NEGATION = re.compile(r"\b(no|not|without|avoid(?:ing)?|allergic to|allergy to|can't (?:eat|have)|cannot (?:eat|have)|don't (?:eat|like|want)|"
                       r"free of|skip(?: the)?|hold the|minus)\b")


def find_foods(q: str) -> tuple[list[str], list[str]]:
    """(foods to use, foods to avoid). Scans for known food names; a negation covers the rest of its clause."""
    have, avoid = [], []
    q = re.sub(r"\bno (?:more|longer|less) than\b|\bno meat\b", " ", q)
    for clause in re.split(r"[.;!?]|,(?=\s*(?:under|ready|made)\b)|,(?=[^,]*\b(?:i have|i've|with|using)\b)|\bbut\b|\bi have\b", q):
        m = _NEGATION.search(clause)
        for text, out in ((clause[:m.start()] if m else clause, have), (clause[m.end():] if m else "", avoid)):
            ts, i = tokens(text), 0
            while i < len(ts):
                n = next((n for n in range(4, 0, -1) if tuple(ts[i:i + n]) in _FOODS and i + n <= len(ts)), 0)
                if n:
                    food = _FOODS[tuple(ts[i:i + n])]
                    free = ts[i + n:i + n + 1] == ["free"]  # "gluten-free", "dairy free"
                    (avoid if free else out).append(food)
                i += max(n, 1)
    avoid = list(dict.fromkeys(avoid))
    return [x for x in dict.fromkeys(have) if x not in avoid and x not in ("nuts", "dairy", "gluten", "shellfish")][:8], avoid[:8]


def parse_constraints(question: str) -> Constraints:
    """Rules, not an LLM: free, instant and testable. Only the full arm and the app use it."""
    q = question.lower()
    c = Constraints()
    q = re.sub(r"half an? hour", "30 minutes", q)
    q = re.sub(r"\ban? hour\b", "1 hour", q)
    c.max_minutes = parse_human_minutes(m[0]) if (m := re.search(
        r"\d+(?:\.\d+)?\s*-?\s*(?:hours?|hrs?)(?:\s*(?:and\s*)?\d+\s*-?\s*min(?:ute)?s?)?|\d+\s*-?\s*min(?:ute)?s?", q)) else None
    c.diet = "vegan" if re.search(r"(?<!not )(?<!non-)vegan", q) else "vegetarian" if re.search(
        r"(?<!not )(?<!non-)vegetarian|meatless|no meat", q) else None
    if m := re.search(r"(?:at least|over|more than|minimum(?: of)?)\s*(\d+)\s*(?:g|grams)(?: of)? protein|(\d+)\s*g\+? (?:of )?protein", q):
        c.min_protein_g = float(m[1] or m[2])
    elif re.search(r"high[- ]protein|protein[- ](?:rich|packed)|lots of protein", q):
        c.min_protein_g = config.HIGH_PROTEIN_G
    if m := re.search(r"(?:under|below|less than|at most|max(?:imum)?)\s*(\d{3,4})\s*(?:k?cal|calories)", q):
        c.max_calories = float(m[1])
    for name in EQUIPMENT:
        if re.search(rf"\b{re.escape(name)}\b", q) and not re.search(rf"(no|without an?|don't have an?) {re.escape(name)}", q):
            c.equipment = name
            break
    c.have, c.exclude = find_foods(q)
    return c


def _parse(s: State) -> State:
    return {"constraints": s.get("given") or parse_constraints(s["question"])}


def _retrieve(s: State) -> State:
    full = s["arm"] == "rag_full"
    k = CANDIDATES if s["arm"] in ("rag_rerank", "rag_full") else K
    return {"recipes": index().search(s["question"], k, s["constraints"] if full else None)}


def _rerank(s: State) -> State:
    return {"recipes": rerank(s["question"], s["recipes"], K, s["constraints"] if s["arm"] == "rag_full" else None)}


def _nutrition(s: State) -> State:
    return {"show_usda": True}  # values are computed at index time, so the lookup costs nothing here


def render(r: Recipe, usda: bool) -> str:
    lines = [f"[{r.id}] {r.title}", f"Time: {r.total_minutes} minutes total. Servings: {r.servings:g}.",
             "Ingredients: " + "; ".join(r.ingredients)]
    if r.instructions:
        lines.append("Method or description: " + r.instructions[:600])
    if usda:
        lines.append(f"USDA, per serving: {r.kcal:.0f} kcal, {r.protein_g:.0f} g protein"
                     if r.kcal is not None else "USDA, per serving: unavailable")
    return "\n".join(lines)


def _generate(s: State) -> State:
    arm, usda, recipes = s["arm"], s.get("show_usda", False), s.get("recipes", [])
    system = SYSTEM + ("" if arm == "plain" else GROUNDED) + (USE_USDA if usda else ESTIMATE)
    user = f"Request: {s['question']}"
    if s.get("given"):
        user += f"\nFilters set by the user: {s['given'].model_dump_json(exclude_defaults=True)}"
    if arm != "plain":
        user += "\n\nRecipes:\n\n" + ("\n\n".join(render(r, usda) for r in recipes) or "(none matched)")
    rec = RunRecord(qid="", question=s["question"], arm=arm, model=s["model"], answer=None,
                    retrieved_ids=[r.id for r in recipes])
    reply = complete(s["model"], system, user, Answer, use_cache=s.get("use_cache", True))
    rec.answer, rec.error = reply.parsed, None if reply.parsed else "unparseable answer"
    rec.input_tokens, rec.output_tokens = reply.input_tokens, reply.output_tokens
    rec.cost_usd, rec.latency_s = reply.cost_usd, reply.latency_s
    return {"record": rec}


@lru_cache(maxsize=1)
def graph():
    g = StateGraph(State)
    for name, fn in [("parse", _parse), ("retrieve", _retrieve), ("rerank", _rerank),
                     ("nutrition", _nutrition), ("generate", _generate)]:
        g.add_node(name, fn)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", lambda s: "generate" if s["arm"] == "plain" else "retrieve", ["generate", "retrieve"])
    g.add_conditional_edges("retrieve", lambda s: {"rag_rerank": "rerank", "rag_full": "rerank", "rag_usda": "nutrition"}
                            .get(s["arm"], "generate"), ["rerank", "nutrition", "generate"])
    g.add_conditional_edges("rerank", lambda s: "nutrition" if s["arm"] == "rag_full" else "generate", ["nutrition", "generate"])
    g.add_edge("nutrition", "generate")
    g.add_edge("generate", END)
    return g.compile()


def answer(question: str, arm: Arm = "rag_full", model: str | None = None, constraints: Constraints | None = None,
           qid: str = "", use_cache: bool = True) -> RunRecord:
    """Run one arm. latency_s is model time plus local time; for a cached reply, model time is as first measured."""
    start = time.perf_counter()
    out = graph().invoke({"question": question, "arm": arm, "model": model or config.GEN_MODEL,
                          "given": constraints, "use_cache": use_cache})
    wall = time.perf_counter() - start
    rec: RunRecord = out["record"]
    rec.qid = qid
    rec.latency_s = wall if wall >= rec.latency_s else rec.latency_s + wall
    return rec

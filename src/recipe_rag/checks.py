"""Code checks. Each returns True (pass), False (fail) or None (does not apply to this question).

Facts come from the source recipe whenever an option cites a real one, not from what the model wrote
about it. Options without a source recipe (all of the plain arm's) are checked on their own fields.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from difflib import SequenceMatcher

import numpy as np

from . import config
from .food_terms import diet_violations, has_ingredient, violations
from .nutrition import FoodTable, food_table
from .schema import Constraints, Option, Recipe, RunRecord

Lookup = Callable[[str], Recipe | None]
# The primary endpoint: every stated limit that code can verify is met. Equipment and meal type need
# judgement, so they belong to the LLM judge. Nutrition accuracy and grounding are
# reported separately, because they cannot be scored alike for all arms (DECISIONS.md, "Primary endpoint").
PRIMARY = ("valid", "time", "have", "exclude", "diet", "targets")


# A caveat admits something only if it names a shortfall. "All recipes meet the request" does not.
_REASSURANCE = re.compile(r"\b(no|not any|without any) (known |major |significant )?(gaps?|issues?|mismatch(es)?|conflicts?|problems?)\b|\bno more than\b|gluten[- ]free|"
                          r"dairy[- ]free|\bnot? (include|contain)s? (any )?(dairy|gluten|nuts?|meat|eggs?|shellfish)\b", re.I)
_SHORTFALL = re.compile(r"\b(not|cannot|can.?t|\w+n't|exceed\w*|longer|however|although|but|lacks?|lacking|missing|none|no recipes?|unable|instead|"
                        r"higher|lower|below|above|slightly|closest|only|over the|(more|less) than)\b", re.I)


def admits_gap(caveat: str | None) -> bool:
    return bool(caveat and _SHORTFALL.search(_REASSURANCE.sub(" ", caveat)))


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def source_recipe(o: Option, lookup: Lookup) -> Recipe | None:
    r = lookup(o.recipe_id.strip("[] ")) if o.recipe_id else None
    return r if r and SequenceMatcher(None, _norm(r.title), _norm(o.title)).ratio() >= 0.6 else None


def is_grounded(o: Option, src: Recipe | None, retrieved: list[str]) -> bool:
    if src is None or src.id not in retrieved or o.total_minutes != src.total_minutes:
        return False
    if src.servings and abs(o.servings - src.servings) > 0.51:
        return False
    stated = [_norm(x) for x in o.ingredients]
    copied = sum(any(_norm(x) in s or s in _norm(x) for s in stated if s) for x in src.ingredients)
    return copied >= 0.8 * len(src.ingredients)


def _pct_error(stated: float | None, ref: float | None) -> float:
    return abs(stated - ref) / ref if stated is not None and ref else float("nan")


def score(rec: RunRecord, c: Constraints, lookup: Lookup, table: FoodTable | None = None) -> dict:
    """Checks on the whole answer, plus two sensitivity versions of the overall pass.

    pass_first: only the first option counts, so giving more options brings no extra risk of failing.
    pass_no_time: the time limit is ignored, because the plain arm's times are its own claims.
    """
    row = score_answer(rec, c, lookup, table)
    first = rec.model_copy(update={"answer": rec.answer.model_copy(update={"options": rec.answer.options[:1]})}) if rec.answer else rec
    row["pass_first"] = score_answer(first, c, lookup, table)["pass"]
    row["pass_no_time"] = all(row[k] is not False for k in PRIMARY if k != "time")
    return row


def score_answer(rec: RunRecord, c: Constraints, lookup: Lookup, table: FoodTable | None = None) -> dict:
    """Flat row of checks and numeric errors for one answer."""
    table = table or food_table()
    row: dict = {"qid": rec.qid, "arm": rec.arm, "model": rec.model, "cost_usd": rec.cost_usd, "latency_s": rec.latency_s}
    options = rec.answer.options if rec.answer else []
    row["valid"] = bool(options)
    row["n_options"] = len(options)
    row["caveat"] = bool(rec.answer and admits_gap(rec.answer.caveat))
    sources = [source_recipe(o, lookup) for o in options]
    foods = [s.ingredients if s else o.ingredients for o, s in zip(options, sources, strict=True)]
    minutes = [s.total_minutes if s else o.total_minutes for o, s in zip(options, sources, strict=True)]

    def applies(active: object, result: bool) -> bool | None:
        return (bool(options) and result) if active else None

    row["time"] = applies(c.max_minutes, all(m is not None and m <= (c.max_minutes or 0) for m in minutes))
    # One option must use everything the user has, and no option may ignore it all.
    used = [[has_ingredient(f, h) for h in c.have] for f in foods]
    row["have"] = applies(c.have, any(all(u) for u in used) and all(any(u) for u in used))
    row["exclude"] = applies(c.exclude, not any(violations(f, x) for f in foods for x in c.exclude))
    row["diet"] = applies(c.diet, not any(diet_violations(f, c.diet) for f in foods))
    row["grounded"] = None if rec.arm == "plain" else applies(
        True, all(is_grounded(o, s, rec.retrieved_ids) for o, s in zip(options, sources, strict=True)))

    refs = [table.compute(o.ingredients, o.servings) for o in options]
    scorable = [(o, r) for o, r in zip(options, refs, strict=True) if r.kcal and r.protein_g]
    target_ok = []
    for r in [table.compute(s.ingredients, s.servings) if s else ref for s, ref in zip(sources, refs, strict=True)]:
        if r.kcal is None:
            continue
        # 10% slack: the reference itself is an estimate, so near-misses are not called failures.
        target_ok.append((not c.min_protein_g or r.protein_g >= 0.9 * c.min_protein_g)
                         and (not c.max_calories or r.kcal <= 1.1 * c.max_calories))
    has_target = c.min_protein_g or c.max_calories
    row["targets"] = None if not has_target or (options and not target_ok) else bool(options) and all(target_ok)

    for name, stated in (("kcal", "calories_kcal"), ("protein", "protein_g")):
        errors = [_pct_error(getattr(o, stated), getattr(r, "kcal" if name == "kcal" else "protein_g")) for o, r in scorable]
        absolute = [abs(getattr(o, stated) - getattr(r, "kcal" if name == "kcal" else "protein_g"))
                    for o, r in scorable if getattr(o, stated) is not None]
        row[f"{name}_ape"] = float(np.nanmedian(errors)) if errors and not np.all(np.isnan(errors)) else float("nan")
        row[f"{name}_abs_err"] = float(np.median(absolute)) if absolute else float("nan")
        row[f"{name}_ok"] = None if not scorable else bool(
            np.mean([not np.isnan(e) and e <= config.NUTRITION_TOLERANCE for e in errors]) > 0.5)
    row["nutrition_scorable"] = len(scorable) / len(options) if options else 0.0
    row["pass"] = all(row[k] is not False for k in PRIMARY)
    return row


FAILURE_TYPES = {
    "no_answer": "No usable answer",
    "time_exceeded": "Over the time limit",
    "missing_ingredient": "Ignores ingredients on hand",
    "forbidden_ingredient": "Contains an excluded or off-diet ingredient",
    "target_missed": "Misses the protein or calorie target",
    "nutrition_misstated": "Calories or protein off by more than 25%",
    "ungrounded": "Changes or invents recipe facts",
    "silent_gap": "Fails a constraint without saying so",
}


def failure_types(row: dict) -> list[str]:
    """All that apply. "silent_gap" looks at the caveat field only, where the prompt asks for admissions.

    It is a keyword rule that cannot tell whether the admission is about the right recipe, so the count is a lower bound.
    """
    def failed(k: str) -> bool:
        return row.get(k) is False or (isinstance(row.get(k), np.bool_) and not row[k])

    out = [name for name, hit in {
        "no_answer": failed("valid"), "time_exceeded": failed("time"), "missing_ingredient": failed("have"),
        "forbidden_ingredient": failed("exclude") or failed("diet"), "target_missed": failed("targets"),
        "nutrition_misstated": failed("kcal_ok") or failed("protein_ok"), "ungrounded": failed("grounded"),
    }.items() if hit]
    if "no_answer" in out:
        return ["no_answer"]
    if failed("pass") and not row["caveat"]:
        out.append("silent_gap")
    return out

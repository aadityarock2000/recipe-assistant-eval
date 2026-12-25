"""Build the 280-question test set. Run: python -m recipe_rag.questions

Gold constraints come first and the wording second, so the labels are right by construction.
Each question also stores how many indexed recipes satisfy it strictly (n_feasible). About one in
seven is deliberately unanswerable from the index, to test whether the assistant admits a gap.
"""
from __future__ import annotations

import json
import random

from . import config
from .retrieval import index
from .schema import Constraints

N = 280
INFEASIBLE = 40
HAVE = [
    ["chicken", "broccoli"], ["chicken", "rice"], ["chicken", "spinach"], ["chicken", "lemon"], ["chicken breast", "garlic"],
    ["chicken", "mushroom"], ["chicken", "black beans"], ["chicken", "avocado"], ["chicken", "bell pepper"], ["chicken", "yogurt"],
    ["ground beef", "rice"], ["ground beef", "potato"], ["ground beef", "cheddar"], ["ground beef", "tomato"], ["beef", "onion"],
    ["ground turkey", "zucchini"], ["ground turkey", "beans"], ["turkey", "spinach"], ["pork", "apple"], ["pork", "cabbage"],
    ["sausage", "kale"], ["sausage", "bell pepper"], ["bacon", "egg"], ["ham", "cheese"], ["shrimp", "garlic"], ["shrimp", "pasta"],
    ["shrimp", "rice"], ["salmon", "lemon"], ["salmon", "dill"], ["salmon", "asparagus"], ["tuna", "white beans"], ["tuna", "pasta"],
    ["egg", "spinach"], ["egg", "potato"], ["egg", "feta"], ["egg", "tomato"], ["egg", "mushroom"], ["tofu", "broccoli"],
    ["tofu", "soy sauce"], ["tofu", "rice"], ["chickpeas", "spinach"], ["chickpeas", "tomato"], ["chickpeas", "cucumber"],
    ["lentils", "carrot"], ["lentils", "tomato"], ["black beans", "corn"], ["black beans", "sweet potato"], ["white beans", "kale"],
    ["quinoa", "cucumber"], ["quinoa", "black beans"], ["pasta", "tomato"], ["pasta", "spinach"], ["pasta", "zucchini"],
    ["rice", "egg"], ["potato", "cheese"], ["sweet potato", "coconut milk"], ["cauliflower", "cheese"], ["cauliflower", "garlic"],
    ["zucchini", "parmesan"], ["eggplant", "tomato"], ["mushroom", "thyme"], ["cabbage", "carrot"], ["beets", "goat cheese"],
    ["avocado", "lime"], ["cottage cheese", "egg"], ["greek yogurt", "berries"], ["oats", "banana"], ["oats", "peanut butter"],
    ["banana", "egg"], ["blueberries", "flour"], ["peanut butter", "honey"], ["apple", "cinnamon"], ["mango", "lime"],
    ["paneer", "spinach"], ["paneer", "peas"], ["paneer", "tomato"], ["chicken"], ["salmon"], ["shrimp"], ["tofu"], ["lentils"],
    ["eggs"], ["ground beef"], ["chickpeas"], ["mushroom"], ["chicken", "broccoli", "rice"], ["egg", "spinach", "feta"],
    ["black beans", "corn", "avocado"], ["pasta", "garlic", "parmesan"], ["chicken", "tomato", "basil"], ["shrimp", "garlic", "butter"],
]
MEALS = ["dinner", "dinner", "dinner", "lunch", "lunch", "breakfast", "snack", "main course", "side dish"]
BREAKFAST = {"egg", "eggs", "oats", "banana", "blueberries", "greek yogurt", "cottage cheese", "bacon", "peanut butter", "berries"}
MINUTES = [15, 20, 25, 30, 30, 30, 40, 45, 60]
EQUIP = ["oven", "stovetop", "grill", "slow cooker", "blender", "air fryer", "microwave", "pressure cooker"]
EXCLUDE = [["nuts"], ["dairy"], ["gluten"], ["shellfish"], ["pork"], ["mushroom"], ["onion"], ["garlic"], ["cilantro"], ["egg"]]
MEATY = {"chicken", "chicken breast", "ground beef", "beef", "ground turkey", "turkey", "pork", "sausage", "bacon", "ham", "shrimp", "salmon", "tuna"}
ANIMAL = {"egg", "eggs", "cheese", "cheddar", "feta", "parmesan", "goat cheese", "yogurt", "greek yogurt", "cottage cheese", "honey", "butter", "paneer"}
# Which constraints a question carries. Weights follow the example request: ingredients plus time is the core.
SHAPES = [("have", "time")] * 5 + [("have", "time", "protein")] * 5 + [("have", "time", "diet")] * 3 + [("have", "time", "exclude")] * 3 + [
    ("time", "protein")] * 2 + [("have", "exclude")] * 2 + [("have", "time", "equipment")] * 3 + [("have", "time", "calories")] * 2 + [
    ("have", "protein", "calories")] * 1 + [("time", "protein", "equipment", "have")] * 2 + [("time", "diet", "protein")] * 2 + [("time", "exclude", "diet")]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _in(equip: str) -> str:
    return f"{'on' if equip in ('grill', 'stovetop') else 'in'} the {equip}"


def draw(rng: random.Random) -> Constraints:
    shape = rng.choice(SHAPES)
    c = Constraints(meal=rng.choice(MEALS))
    if "have" in shape:
        c.have = list(rng.choice(HAVE))
        if set(c.have) <= BREAKFAST:
            c.meal = rng.choice(["breakfast", "snack"])
        elif c.meal in ("breakfast", "snack"):
            c.meal = "dinner"
    if "time" in shape:
        c.max_minutes = rng.choice(MINUTES)
    if "protein" in shape:
        c.min_protein_g = rng.choice([config.HIGH_PROTEIN_G] * 3 + [20.0, 30.0])
    if "calories" in shape:
        c.max_calories = rng.choice([400.0, 500.0, 600.0, 700.0])
    if "diet" in shape:
        c.diet = "vegan" if not (set(c.have) & (MEATY | ANIMAL)) and rng.random() < 0.4 else "vegetarian"
        if set(c.have) & MEATY:
            c.diet = None
            c.exclude = ["dairy"]
    if "exclude" in shape:
        c.exclude = list(rng.choice([e for e in EXCLUDE if not set(e) & {h.rstrip("s") for h in c.have}]))
        if c.exclude == ["dairy"] and set(c.have) & ANIMAL - {"egg", "eggs", "honey"} or c.exclude == ["gluten"] and "pasta" in c.have \
                or c.exclude == ["shellfish"] and "shrimp" in c.have or c.exclude == ["pork"] and set(c.have) & {"pork", "ham", "bacon", "sausage"}:
            c.exclude = ["cilantro"]
    if "equipment" in shape:
        c.equipment = rng.choice(EQUIP)
        if c.equipment in ("slow cooker", "pressure cooker"):
            c.max_minutes = 60 if c.equipment == "pressure cooker" else None
        if c.equipment == "blender":
            c.have, c.meal = list(rng.choice([["banana", "yogurt"], ["berries", "yogurt"], ["mango", "yogurt"], ["avocado", "lime"]])), "snack"
            c.min_protein_g = None
    return c


def phrase(c: Constraints, rng: random.Random) -> str:
    """Several voices, because real requests are not all full sentences."""
    diet = c.diet or ""
    protein = "" if not c.min_protein_g else rng.choice(["high-protein"]) if c.min_protein_g == config.HIGH_PROTEIN_G else ""
    grams = f"at least {c.min_protein_g:.0f}g protein" if c.min_protein_g and not protein else ""
    have = _join(c.have) if c.have else ""
    time = f"{c.max_minutes} minutes" if c.max_minutes else ""
    no = _join(c.exclude) if c.exclude else ""
    kcal = f"under {c.max_calories:.0f} calories" if c.max_calories else ""
    equip = c.equipment or ""
    adj = " ".join(x for x in (protein, diet) if x)
    style = rng.randrange(6)
    if style == 0:  # terse
        bits = [f"{adj} {c.meal}".strip(), equip, f"under {time}" if time else "", kcal, grams, f"no {no}" if no else "", f"I have {have}" if have else ""]
        return ", ".join(b for b in bits if b)
    if style == 1:
        s = f"What can I make for {c.meal}" + (f" with {have}" if have else "") + (f" in under {time}" if time else "") + "?"
        extra = [f"It should be {adj}." if adj else "", f"I want to use my {equip}." if equip else "", f"No {no} please." if no else "",
                 f"Keep it {kcal} per serving." if kcal else "", f"I need {grams}." if grams else ""]
        return " ".join([s] + [e for e in extra if e])
    if style == 2:
        s = (f"I have {have} to use up. " if have else "") + f"Need a {adj + ' ' if adj else ''}{c.meal} idea"
        s += (f", {time} max" if time else "") + (f", {kcal}" if kcal else "") + (f", {grams}" if grams else "") + "."
        return s + (f" I only have a {equip}." if equip and equip != "stovetop" else " Cooking on the stovetop." if equip else "") + (f" I'm avoiding {no}." if no else "")
    if style == 3:
        s = f"Looking for a {adj + ' ' if adj else ''}{c.meal} recipe" + (f" that uses {have}" if have else "")
        s += (f" {'and' if have else 'that'} takes no more than {time}" if time else "") + "."
        return s + (f" Keep it {kcal} a serving." if kcal else "") + (f" With {grams}." if grams else "") + (f" Must work {_in(equip)}." if equip else "") + (f" Someone can't eat {no}." if no else "")
    if style == 4:
        s = f"Quick question: {have or 'nothing special'} in the fridge" + (f" and {time} before everyone gets hungry" if time else "") + f". Any {adj + ' ' if adj else ''}{c.meal} suggestions?"
        return s + (f" Has to be without {no}." if no else "") + (f" I want to use the {equip}." if equip else "") + (f" {kcal.capitalize()} each." if kcal else "") + (f" {grams.capitalize()}." if grams else "")
    s = f"Suggest up to 3 {adj + ' ' if adj else ''}{c.meal} options" + (f" using {have}" if have else "") + (f", ready within {time}" if time else "")
    return s + (f", {kcal}" if kcal else "") + (f", {grams}" if grams else "") + (f", made {_in(equip)}" if equip else "") + (f", without {no}" if no else "") + "."


def build() -> list[dict]:
    rng = random.Random(config.SEED)
    idx = index()
    want = {True: N - INFEASIBLE, False: INFEASIBLE}
    out, seen = [], set()
    for _ in range(20000):
        if not any(want.values()):
            break
        c = draw(rng)
        key = c.model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        n = len(idx.matching(c))
        if not want[n > 0]:
            continue
        want[n > 0] -= 1
        out.append({"question": phrase(c, rng), "gold": c.model_dump(exclude_defaults=True), "n_feasible": n})
    if any(want.values()):
        raise RuntimeError(f"could not fill the test set: {want}")
    rng.shuffle(out)
    return [{"qid": f"q{i:03d}", **q} for i, q in enumerate(out, 1)]


if __name__ == "__main__":
    qs = build()
    config.EVAL.mkdir(parents=True, exist_ok=True)
    config.QUESTIONS.write_text("".join(json.dumps(q) + "\n" for q in qs))
    print(len(qs), "questions,", sum(q["n_feasible"] == 0 for q in qs), "unanswerable from the index")

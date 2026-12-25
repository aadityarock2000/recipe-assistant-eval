"""Deterministic ingredient matching: does this line contain that food, and does it break a diet?"""
from __future__ import annotations

import re
from functools import lru_cache

from .nutrition import tokens

SYNONYMS = {
    "scallion": ["green onion", "spring onion"], "green onion": ["scallion", "spring onion"],
    "chickpea": ["garbanzo"], "cilantro": ["coriander leaves", "fresh coriander"], "eggplant": ["aubergine"],
    "zucchini": ["courgette"], "shrimp": ["prawn"], "bell pepper": ["capsicum", "red pepper", "green pepper"],
    "ground beef": ["minced beef", "beef mince", "hamburger"], "yogurt": ["yoghurt", "curd"], "arugula": ["rocket"],
}
# "coconut milk" is not milk; "peanut butter" is not butter; "vegetable broth" is not meat, and so on.
_DECOYS = {
    "milk": r"(coconut|almond|soy|oat|rice|cashew) milk", "butter": r"(peanut|almond|cashew|nut|apple|cocoa|vegan) butter",
    "cream": r"(cream of tartar|coconut cream)", "egg": r"egg ?plant|eggless", "cheese": r"vegan cheese",
    "chicken": r"chicken[- ]?(less|style)", "nut": r"nutmeg|coconut|butternut|doughnut|donut|chestnut",
    "beef": r"beef ?steak tomato", "fish": r"$^", "ham": r"$^", "honey": r"honey ?dew",
}
MEAT = ("chicken beef pork bacon ham turkey lamb sausage veal duck prosciutto pancetta chorizo salami pepperoni steak goose "
        "venison rabbit hamburger meatball brisket liver bison fish salmon tuna shrimp prawn crab lobster anchovy cod "
        "tilapia halibut scallop clam mussel oyster squid sardine trout haddock mackerel catfish snapper gelatin lard "
        "worcestershire mince meat").split()
DAIRY_EGG = ("milk butter cream cheese yogurt yoghurt egg honey buttermilk ghee paneer parmesan mozzarella cheddar feta "
             "ricotta mascarpone gruyere brie mayonnaise whey").split()
GROUPS = {
    "nuts": "almond walnut pecan cashew pistachio hazelnut peanut macadamia nut".split(),
    "dairy": "milk butter cream cheese yogurt yoghurt buttermilk ghee paneer parmesan mozzarella cheddar feta ricotta "
             "mascarpone gruyere brie whey".split(),
    "gluten": "flour bread pasta spaghetti noodle breadcrumb couscous barley tortilla cracker macaroni penne "
              "linguine fettuccine lasagna seitan bulgur panko".split(),
    "shellfish": "shrimp prawn crab lobster scallop clam mussel oyster".split(),
    "pork": "pork bacon ham prosciutto pancetta chorizo salami pepperoni lard".split(),
    "fish": "fish salmon tuna anchovy cod tilapia halibut sardine trout haddock mackerel catfish snapper".split(),
}
_GLUTEN_FREE = re.compile(r"(rice|corn|almond|coconut|chickpea|tapioca|potato|buckwheat|gluten[- ]free)\s+(flour|noodles?|"
                          r"pasta|bread|tortillas?)|corn tortilla|cornflour|flourless", re.I)


@lru_cache(maxsize=200_000)
def _line_tokens(line: str) -> tuple[str, ...]:
    return tuple(tokens(line))


@lru_cache(maxsize=10_000)
def _wanted(food: str) -> tuple[tuple[tuple[str, ...], re.Pattern | None], ...]:
    out = []
    for name in [food, *SYNONYMS.get(" ".join(tokens(food)), [])]:
        want = tuple(tokens(name))
        if want:
            decoy = _DECOYS.get(want[0]) if len(want) == 1 else None
            out.append((want, re.compile(decoy) if decoy else None))
    return tuple(out)


@lru_cache(maxsize=500_000)
def line_has(line: str, food: str) -> bool:
    """True when the food's words appear next to each other in the line."""
    text = line.lower()
    for want, decoy in _wanted(food):
        have = _line_tokens(text)
        if want[0] in have and decoy:
            have = _line_tokens(decoy.sub(" ", text))
        if any(have[i:i + len(want)] == want for i in range(len(have) - len(want) + 1)):
            return True
    return False


def has_ingredient(ingredients: list[str], food: str) -> bool:
    return any(line_has(x, food) for x in ingredients)


def violations(ingredients: list[str], excluded: str) -> list[str]:
    """Lines breaking an exclusion. Group names such as "nuts" and "dairy" expand to their members."""
    words = GROUPS.get(excluded.lower(), [excluded])
    out = []
    for line in ingredients:
        text = _GLUTEN_FREE.sub(" ", line) if excluded.lower() == "gluten" else line
        if any(line_has(text, w) for w in words):
            out.append(line)
    return out


def diet_violations(ingredients: list[str], diet: str | None) -> list[str]:
    if not diet:
        return []
    banned = MEAT + (DAIRY_EGG if diet == "vegan" else [])
    plant = re.compile(r"\b(vegan|vegetarian|veggie|vegetable|meatless|plant[- ]based|mock|imitation|tofu|soy|tempeh|seitan)\b", re.I)
    return [x for x in ingredients if not plant.search(x) and any(line_has(x, w) for w in banned)]


EQUIPMENT = {
    "air fryer": r"air[- ]?fr(yer|ied|y)", "slow cooker": r"slow[- ]?cook(er|ed)?|crock[- ]?pot",
    "oven": r"\boven|\bbak(e|ed|ing)\b|\broast", "grill": r"\bgrill|barbecue|bbq", "stovetop": r"skillet|saucepan|\bpan\b|wok|"
    r"stir[- ]?fr|saut|simmer|stove", "blender": r"blend(er)?\b|smoothie|pur[eé]e", "no-cook": r"no[- ]?(cook|bake)|salad|smoothie",
    "microwave": r"microwave", "pressure cooker": r"pressure[- ]?cook|instant ?pot",
}


def mentions_equipment(text: str, equipment: str) -> bool:
    return bool(re.search(EQUIPMENT.get(equipment, re.escape(equipment)), text, re.I))

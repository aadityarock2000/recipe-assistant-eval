"""Calories and protein per serving, computed from an ingredient list with USDA FoodData Central.

This module is the numeric reference for the study. It runs on the ingredient list in the answer
being scored, so the plain LLM (which has no source recipe) is scored the same way as the RAG arms.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config
from .units import MASS_G, VOLUME_ML, parse_ingredient

# Contribute ~nothing per serving, so they count as resolved with zero grams.
NEGLIGIBLE = re.compile(r"\b(water|ice|salt|pepper(corns?)?|bay lea(f|ves)|vanilla( extract)?|baking (soda|powder)|bicarbonate|liquid smoke|(almond|lemon|peppermint) extract|zest|saffron|star anise|"
                        r"cooking spray|food colou?ring|cream of tartar)\b")
NOT_NEGLIGIBLE = re.compile(r"\b(bell|red|green|yellow|jalape|chil[ie]|sweet|orange) .*pepper|peppers\b|water ?(melon|cress|chestnut)|"
                            r"ice cream|unsalted|salted (butter|peanut)|salt pork")
# Everyday names -> words that identify the plain USDA SR Legacy entry. First description match wins.
ALIASES: dict[str, str] = {
    "butter": "Butter, salted", "unsalted butter": "Butter, without salt", "egg": "Egg, whole, raw, fresh",
    "egg white": "Egg, white, raw, fresh", "egg yolk": "Egg, yolk, raw, fresh",
    "flour": "Wheat flour, white, all-purpose, enriched, bleached", "all-purpose flour": "Wheat flour, white, all-purpose, enriched, bleached",
    "sugar": "Sugars, granulated", "brown sugar": "Sugars, brown", "powdered sugar": "Sugars, powdered",
    "milk": "Milk, whole, 3.25% milkfat, with added vitamin D", "heavy cream": "Cream, fluid, heavy whipping",
    "cream": "Cream, fluid, heavy whipping", "sour cream": "Cream, sour, cultured", "cream cheese": "Cheese, cream",
    "buttermilk": "Milk, buttermilk, fluid, cultured, lowfat", "yogurt": "Yogurt, plain, whole milk",
    "greek yogurt": "Yogurt, Greek, plain, whole milk", "olive oil": "Oil, olive, salad or cooking",
    "vegetable oil": "Oil, soybean, salad or cooking", "oil": "Oil, soybean, salad or cooking",
    "canola oil": "Oil, canola", "coconut oil": "Oil, coconut", "sesame oil": "Oil, sesame, salad or cooking",
    "ghee": "Butter, Clarified butter (ghee)", "honey": "Honey", "maple syrup": "Syrups, maple",
    "garlic": "Garlic, raw", "onion": "Onions, raw", "red onion": "Onions, raw", "shallot": "Shallots, raw",
    "green onion": "Onions, spring or scallions", "scallion": "Onions, spring or scallions", "ginger": "Ginger root, raw",
    "tomato": "Tomatoes, red, ripe, raw, year round average", "cherry tomato": "Tomatoes, red, ripe, raw, year round average",
    "tomato paste": "Tomato products, canned, paste, without salt added", "tomato sauce": "Tomato products, canned, sauce",
    "crushed tomato": "Tomatoes, crushed, canned", "spinach": "Spinach, raw", "baby spinach": "Spinach, raw", "kale": "Kale, raw",
    "carrot": "Carrots, raw", "celery": "Celery, raw", "potato": "Potatoes, flesh and skin, raw",
    "sweet potato": "Sweet potato, raw, unprepared", "bell pepper": "Peppers, sweet, red, raw",
    "red bell pepper": "Peppers, sweet, red, raw", "green bell pepper": "Peppers, sweet, green, raw",
    "jalapeno": "Peppers, jalapeno, raw", "mushroom": "Mushrooms, white, raw", "zucchini": "Squash, summer, zucchini, includes skin, raw",
    "broccoli": "Broccoli, raw", "cauliflower": "Cauliflower, raw", "cabbage": "Cabbage, raw", "eggplant": "Eggplant, raw",
    "cucumber": "Cucumber, with peel, raw", "avocado": "Avocados, raw, all commercial varieties",
    "chicken breast": "Chicken, broiler or fryers, breast, skinless, boneless, meat only, raw", "chicken": "Chicken, broilers or fryers, meat only, raw",
    "boneless skinless chicken breast": "Chicken, broiler or fryers, breast, skinless, boneless, meat only, raw",
    "chicken thigh": "Chicken, broilers or fryers, dark meat, thigh, meat only, raw", "ground beef": "Beef, ground, 80% lean meat / 20% fat, raw",
    "beef": "Beef, chuck, arm pot roast, separable lean and fat", "ground turkey": "Turkey, Ground, raw", "bacon": "Pork, cured, bacon, unprepared",
    "pork": "Pork, fresh, loin, whole, separable lean and fat, raw", "sausage": "Sausage, Italian, pork, mild, raw", "ham": "Ham, sliced, regular",
    "shrimp": "Crustaceans, shrimp, raw", "salmon": "Fish, salmon, Atlantic, farmed, raw", "tuna": "Fish, tuna, light, canned in water, drained",
    "tofu": "Tofu, raw, firm, prepared with calcium sulfate", "tempeh": "Tempeh",
    "paneer": "Cheese, white, queso blanco",  # SR Legacy has no paneer; closest acid-set fresh cheese
    "cheddar": "Cheese, cheddar", "cheddar cheese": "Cheese, cheddar", "cheese": "Cheese, cheddar",
    "parmesan": "Cheese, parmesan, grated", "parmesan cheese": "Cheese, parmesan, grated",
    "mozzarella": "Cheese, mozzarella, whole milk", "mozzarella cheese": "Cheese, mozzarella, whole milk",
    "feta": "Cheese, feta", "feta cheese": "Cheese, feta", "ricotta": "Cheese, ricotta, whole milk",
    "ricotta cheese": "Cheese, ricotta, whole milk", "cottage cheese": "Cheese, cottage, creamed",
    "goat cheese": "Cheese, goat, soft type", "rice": "Rice, white, long-grain, regular, raw", "white rice": "Rice, white, long-grain, regular, raw",
    "brown rice": "Rice, brown, long-grain, raw", "pasta": "Pasta, dry, enriched", "spaghetti": "Pasta, dry, enriched",
    "noodle": "Noodles, egg, dry, enriched", "quinoa": "Quinoa, uncooked", "oat": "Cereals, oats, regular and quick, not fortified, dry",
    "rolled oat": "Cereals, oats, regular and quick, not fortified, dry", "bread": "Bread, white, commercially prepared",
    "bread crumb": "Bread, crumbs, dry, grated, plain", "breadcrumb": "Bread, crumbs, dry, grated, plain",
    "chickpea": "Chickpeas (garbanzo beans, bengal gram), mature seeds, canned, drained",
    "black bean": "Beans, black, mature seeds, canned", "kidney bean": "Beans, kidney, all types, mature seeds, canned",
    "white bean": "Beans, white, mature seeds, canned", "lentil": "Lentils, raw", "red lentil": "Lentils, pink or red, raw",
    "pea": "Peas, green, frozen, unprepared", "corn": "Corn, sweet, yellow, raw", "chicken broth": "Soup, chicken broth, ready-to-serve",
    "chicken stock": "Soup, stock, chicken, home-prepared", "vegetable broth": "Soup, vegetable broth, ready to serve",
    "beef broth": "Soup, beef broth or bouillon canned, ready-to-serve", "coconut milk": "Nuts, coconut milk, canned",
    "soy sauce": "Soy sauce made from soy and wheat (shoyu)", "vinegar": "Vinegar, distilled", "lemon juice": "Lemon juice, raw",
    "lime juice": "Lime juice, raw", "lemon": "Lemons, raw, without peel", "lime": "Limes, raw", "orange": "Oranges, raw, all commercial varieties",
    "apple": "Apples, raw, with skin", "banana": "Bananas, raw", "blueberry": "Blueberries, raw", "strawberry": "Strawberries, raw",
    "peanut butter": "Peanut butter, smooth style, with salt", "peanut": "Peanuts, all types, raw", "almond": "Nuts, almonds",
    "walnut": "Nuts, walnuts, english", "pecan": "Nuts, pecans", "cashew": "Nuts, cashew nuts, raw", "mayonnaise": "Salad dressing, mayonnaise, regular",
    "mustard": "Mustard, prepared, yellow", "dijon mustard": "Mustard, prepared, yellow", "ketchup": "Catsup",
    "cocoa powder": "Cocoa, dry powder, unsweetened", "chocolate chip": "Candies, semisweet chocolate", "cornstarch": "Cornstarch",
    "cilantro": "Coriander (cilantro) leaves, raw", "parsley": "Parsley, fresh", "basil": "Basil, fresh", "mint": "Spearmint, fresh",
    "dill": "Dill weed, fresh", "oregano": "Spices, oregano, dried", "thyme": "Spices, thyme, dried", "rosemary": "Spices, rosemary, dried",
    "cumin": "Spices, cumin seed", "paprika": "Spices, paprika", "cinnamon": "Spices, cinnamon, ground", "turmeric": "Spices, turmeric, ground",
    "chili powder": "Spices, chili powder", "garam masala": "Spices, curry powder", "curry powder": "Spices, curry powder",
    "coriander": "Spices, coriander seed", "nutmeg": "Spices, nutmeg, ground", "cayenne": "Spices, pepper, red or cayenne",
    "garlic powder": "Spices, garlic powder", "onion powder": "Spices, onion powder", "tortilla": "Tortillas, ready-to-bake or -fry, flour",
    "wine": "Alcoholic beverage, wine, table, white", "white wine": "Alcoholic beverage, wine, table, white",
    "sesame seed": "Seeds, sesame seeds, whole, dried", "bread flour": "Wheat flour, white, bread, enriched", "chicken bouillon": "Soup, chicken broth cubes, dry",
    "beef bouillon": "Soup, beef broth, cubed, dry", "blue cheese": "Cheese, blue", "frozen corn": "Corn, sweet, yellow, frozen, kernels cut off cob, unprepared",
    "white wine vinegar": "Vinegar, distilled", "spaghetti sauce": "Sauce, pasta, spaghetti/marinara, ready-to-serve", "whole milk": "Milk, whole, 3.25% milkfat, with added vitamin D",
    "shortening": "Shortening, vegetable, household, composite", "monterey jack cheese": "Cheese, monterey", "apple cider": "Apple juice, canned or bottled, unsweetened, without added ascorbic acid",
    "pinto bean": "Beans, pinto, mature seeds, canned", "cannellini bean": "Beans, white, mature seeds, canned", "hazelnut": "Nuts, hazelnuts or filberts", "half-and-half": "Cream, fluid, half and half",
    "red chilli": "Peppers, hot chili, red, raw", "chilli": "Peppers, hot chili, red, raw", "green chilli": "Peppers, hot chili, green, raw", "courgette": "Squash, summer, zucchini, includes skin, raw",
    "macaroni": "Pasta, dry, enriched", "scallop": "Mollusks, scallop, mixed species, raw", "crabmeat": "Crustaceans, crab, blue, canned", "hamburger bun": "Rolls, hamburger or hotdog, plain",
    "cornflour": "Cornstarch", "sherry": "Alcoholic beverage, wine, dessert, dry", "beer": "Alcoholic beverage, beer, regular, all", "creme fraiche": "Cream, sour, cultured", "crème fraîche": "Cream, sour, cultured",
    "gelatine": "Gelatins, dry powder, unsweetened", "corn tortilla": "Tortillas, ready-to-bake or -fry, corn", "chicken thighs": "Chicken, broilers or fryers, dark meat, thigh, meat only, raw",
    "tomato puree": "Tomato products, canned, puree, without salt added", "tomato purée": "Tomato products, canned, puree, without salt added", "red pepper flake": "Spices, pepper, red or cayenne", "vegetable stock": "Soup, vegetable broth, ready to serve", "beef stock": "Soup, stock, beef, home-prepared",
    "salsa": "Sauce, salsa, ready-to-serve", "black olive": "Olives, ripe, canned", "yeast": "Leavening agents, yeast, baker's, active dry",
    "pumpkin puree": "Pumpkin, canned, without salt", "allspice": "Spices, allspice, ground", "ground clove": "Spices, cloves, ground",
    "whole clove": "Spices, cloves, ground", "sage": "Spices, sage, ground", "italian seasoning": "Spices, oregano, dried", "coconut": "Nuts, coconut meat, dried (desiccated), sweetened, shredded",
    "barbecue sauce": "Sauce, barbecue", "yellow onion": "Onions, raw", "white onion": "Onions, raw", "hot sauce": "Sauce, ready-to-serve, pepper or hot",
    "worcestershire sauce": "Sauce, worcestershire", "marjoram": "Spices, marjoram, dried", "tarragon": "Spices, tarragon, dried", "red wine": "Alcoholic beverage, wine, table, red",
}
# Grams for counts and household units the USDA portion table does not cover.
# Whole items whose USDA entry has no count portion.
COUNT_GRAMS = {"shallot": 25.0, "onion": 110.0}
UNIT_GRAMS = {"pinch": 0.4, "sprig": 1.0, "clove": 3.0, "stick": 113.0, "slice": 28.0, "handful": 30.0,
              "stalk": 40.0, "bunch": 100.0, "head": 500.0, "can": 400.0, "package": 250.0, "piece": 100.0, "fillet": 170.0}
DEFAULT_DENSITY = 0.6  # g/ml for a solid with no USDA cup weight; liquids nearly always have one


def singular(word: str) -> str:
    if len(word) <= 3 or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("oes", "ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("leaves"):
        return word[:-6] + "leaf"
    return word[:-1] if word.endswith("s") else word


def tokens(text: str) -> list[str]:
    return [singular(t) for t in re.findall(r"[a-z\u00c0-\u024f]+", text.lower())]


@dataclass(frozen=True)
class Food:
    fdc_id: int
    description: str
    kcal: float  # per 100 g
    protein: float  # per 100 g
    portions: tuple[tuple[str, float], ...]  # (unit text, grams for one)


@dataclass
class Nutrition:
    kcal: float | None
    protein_g: float | None
    coverage: float
    lines: list[dict] = field(default_factory=list)


class FoodTable:
    def __init__(self, frame: pd.DataFrame):
        self.foods = [
            Food(int(r.fdc_id), r.description, float(r.kcal), float(r.protein),
                 tuple((u, float(g)) for u, g in json.loads(r.portions)))
            for r in frame.itertuples()
        ]
        self._by_token: dict[str, set[int]] = defaultdict(set)
        self._tokens = []
        for i, f in enumerate(self.foods):
            ts = tokens(f.description)
            self._tokens.append(ts)
            for t in ts:
                self._by_token[t].add(i)
        self._alias: dict[tuple[str, ...], Food] = {}
        for name, prefix in ALIASES.items():
            hits = [f for f in self.foods if f.description.lower().startswith(prefix.lower())]
            if hits:
                self._alias[tuple(tokens(name))] = min(hits, key=lambda f: len(f.description))
        self._cache: dict[str, Food | None] = {}

    @classmethod
    def load(cls, path: Path = config.FDC_FOODS) -> FoodTable:
        return cls(pd.read_parquet(path))

    def match(self, name: str) -> Food | None:
        if name not in self._cache:
            self._cache[name] = self._match(name)
        return self._cache[name]

    def _match(self, name: str) -> Food | None:
        ts = tokens(name)
        if not ts:
            return None
        # Longest alias found as a contiguous run; ties go to the later (head noun) one.
        best = None
        for n in range(min(len(ts), 4), 0, -1):
            for i in range(len(ts) - n, -1, -1):
                if tuple(ts[i:i + n]) in self._alias:
                    best = self._alias[tuple(ts[i:i + n])]
                    break
            if best:
                break
        if best and n == len(ts):
            return best
        scored = self._lexical(ts)
        if scored and scored[0] >= 0.99:  # USDA has an entry naming every word
            return scored[1]
        return best or (scored[1] if scored and scored[0] >= 0.6 else None)

    def _lexical(self, ts: list[str]) -> tuple[float, Food] | None:
        pool = set().union(*(self._by_token.get(t, set()) for t in ts))
        best = None
        for i in pool:
            desc = self._tokens[i]
            if ts[-1] not in desc:  # the head noun must be there: "tomato soup" is not "tomato"
                continue
            overlap = sum(t in desc for t in ts) / len(ts)
            first = desc[0] in ts  # USDA puts the food first, qualifiers after
            rank = (overlap, first, "raw" in desc, -len(desc))
            if best is None or rank > best[0]:
                best = (rank, i)
        if not best or not best[0][1]:
            return None
        return best[0][0], self.foods[best[1]]

    def grams(self, food: Food, qty: float | None, unit: str | None) -> float | None:
        if qty is None:
            return None
        if unit in MASS_G:
            return qty * MASS_G[unit]
        if unit in VOLUME_ML:
            ml = qty * VOLUME_ML[unit]
            for u in ("cup", "tbsp", "tsp", "fl oz"):
                for text, g in food.portions:
                    if text.startswith(u):
                        return ml / VOLUME_ML[u] * g
            return ml * DEFAULT_DENSITY
        if unit:
            for text, g in food.portions:
                if text.startswith(unit):
                    return qty * g
            return qty * UNIT_GRAMS[unit] if unit in UNIT_GRAMS else None
        for key in ("medium", "whole", "large", "fruit", "breast", "each", "small", "extra"):
            for text, g in food.portions:
                if text.startswith(key):
                    return qty * g
        counts = [g for t, g in food.portions if not t.startswith(("cup", "tbsp", "tsp", "fl oz", "oz", "lb"))]
        if counts:
            return qty * counts[0]
        return next((qty * g for k, g in COUNT_GRAMS.items() if food.description.lower().startswith(k)), None)

    def compute(self, ingredients: list[str], servings: float | None) -> Nutrition:
        """Per-serving totals. kcal and protein are None when coverage or servings are inadequate."""
        kcal = protein = 0.0
        resolved, lines = 0, []
        for raw in ingredients:
            ing = parse_ingredient(raw)
            low = raw.lower()
            if (NEGLIGIBLE.search(low) and not NOT_NEGLIGIBLE.search(low)) or (ing.qty is None and re.search(
                    r"to taste|garnish|for (serving|greasing|frying)|optional|as needed", low)):
                resolved += 1
                lines.append({"line": raw, "food": "(negligible)", "grams": 0.0})
                continue
            food = self.match(ing.name)
            grams = self.grams(food, ing.qty, ing.unit) if food else None
            if food is None or grams is None or grams > 5000:
                lines.append({"line": raw, "food": food.description if food else None, "grams": None})
                continue
            resolved += 1
            kcal += food.kcal * grams / 100
            protein += food.protein * grams / 100
            lines.append({"line": raw, "food": food.description, "grams": round(grams, 1)})
        coverage = resolved / len(ingredients) if ingredients else 0.0
        if not servings or servings <= 0 or coverage < config.MIN_NUTRITION_COVERAGE or kcal <= 0:
            return Nutrition(None, None, coverage, lines)
        return Nutrition(kcal / servings, protein / servings, coverage, lines)


@lru_cache(maxsize=1)
def food_table() -> FoodTable:
    return FoodTable.load()


def build_fdc_table(csv_dir: Path) -> pd.DataFrame:
    """Reduce the FDC 'SR Legacy' CSV release to what this study uses. Source data is CC0."""
    food = pd.read_csv(csv_dir / "food.csv", usecols=["fdc_id", "description"])
    fn = pd.read_csv(csv_dir / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"], low_memory=False)
    wide = (fn[fn.nutrient_id.isin([1008, 1003])]
            .pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")
            .rename(columns={1008: "kcal", 1003: "protein"}))
    por = pd.read_csv(csv_dir / "food_portion.csv", low_memory=False)
    out: dict[int, list] = defaultdict(list)
    for r in por.itertuples():
        unit = str(getattr(r, "modifier", "") or getattr(r, "portion_description", "") or "").lower().strip()
        if unit and unit != "nan" and r.gram_weight and r.amount:
            out[r.fdc_id].append((unit, round(r.gram_weight / r.amount, 3)))
    df = food.merge(wide, left_on="fdc_id", right_index=True).dropna(subset=["kcal", "protein"])
    df["portions"] = [json.dumps(out.get(i, [])) for i in df.fdc_id]
    return df.reset_index(drop=True)

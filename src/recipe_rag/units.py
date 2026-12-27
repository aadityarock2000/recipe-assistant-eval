"""Parse free-text ingredient lines ("1 1/2 cups spinach, chopped") into quantity, unit and name."""
from __future__ import annotations

import re
from dataclasses import dataclass

MASS_G = {"g": 1.0, "kg": 1000.0, "oz": 28.3495, "lb": 453.592, "mg": 0.001}
VOLUME_ML = {"ml": 1.0, "cl": 10.0, "dl": 100.0, "l": 1000.0, "tsp": 4.92892, "tbsp": 14.7868,
             "cup": 236.588, "fl oz": 29.5735, "pint": 473.176, "quart": 946.353, "gallon": 3785.41}
_ALIASES = {
    "g": "g gr gram grams gm gms", "kg": "kg kilo kilos kilogram kilograms", "mg": "mg",
    "oz": "oz ounce ounces", "lb": "lb lbs pound pounds", "ml": "ml milliliter milliliters millilitre millilitres",
    "cl": "cl", "dl": "dl", "l": "l liter liters litre litres", "tsp": "tsp tsps teaspoon teaspoons t",
    "tbsp": "tbsp tbsps tbs tablespoon tablespoons T", "cup": "cup cups c", "pint": "pint pints pt",
    "quart": "quart quarts qt", "gallon": "gallon gallons gal",
    "clove": "clove cloves", "slice": "slice slices", "can": "can cans tin tins", "stick": "stick sticks",
    "package": "package packages pkg packet packets", "bunch": "bunch bunches", "head": "head heads",
    "sprig": "sprig sprigs", "stalk": "stalk stalks rib ribs", "pinch": "pinch pinches dash dashes",
    "piece": "piece pieces", "handful": "handful handfuls", "fillet": "fillet fillets",
}
UNIT = {a: u for u, names in _ALIASES.items() for a in names.split()}
_FRACTIONS = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅛": "1/8", "⅜": "3/8",
              "⅝": "5/8", "⅞": "7/8", "⅕": "1/5", "⅙": "1/6"}
_NUM = r"(?:\d+[\s-]+\d+/\d+|\d+/\d+|\d*\.\d+|\d+)"
_QTY = re.compile(rf"^\s*(?:about|approx\.?|approximately|around)?\s*({_NUM})(?:\s*(?:-|–|to|or)\s*({_NUM}))?\s*", re.I)
# "1 (15-ounce) can beans", "2 (6 oz) fillets": the parenthesised weight is the real amount.
_PACK = re.compile(rf"\(?\s*({_NUM})\s*-?\s*(ounces?|oz\.?|grams?|g|pounds?|lbs?\.?|ml)\s*\.?\)?\s*", re.I)
# "2 x 400g cans chickpeas": the multiplied weight is the amount.
_TIMES = re.compile(rf"^\s*(\d+)\s*[x×]\s*({_NUM})\s*-?\s*(ounces?|oz|grams?|g|kg|pounds?|lbs?|ml|l)\b\.?(?:\s*/\s*{_NUM}\s*(?:oz|lb|fl oz|g))?\s*", re.I)
_NOISE = re.compile(r"\b(fresh(ly)?|large|small|medium|finely|coarsely|roughly|thinly|chopped|minced|diced|sliced|"
                    r"grated|shredded|peeled|crushed|melted|softened|packed|heaping|level|scant|organic|good|quality|"
                    r"optional|plus|more|extra|divided|cubed|cut|into|pieces|trimmed|rinsed|drained|cooked|uncooked|"
                    r"raw|ripe|vine-ripened|skinless|boneless|skin-on|bone-in|lean|wild|dried|dry|heaped|rounded|knob|warm|cold|room|temperature|beaten|halved|quartered|toasted|sifted|for|serving|garnish|"
                    r"to|taste|needed|as|of|the|a|an|your|favorite|if|desired|about)\b", re.I)


@dataclass(frozen=True)
class Ingredient:
    raw: str
    qty: float | None
    unit: str | None  # canonical; None means a bare count ("2 eggs") or no quantity
    name: str


def _number(text: str) -> float | None:
    try:
        total = 0.0
        for part in re.split(r"[\s-]+", text):
            if "/" in part:
                a, b = part.split("/")
                total += float(a) / float(b)
            else:
                total += float(part)
        return total
    except (ValueError, ZeroDivisionError):
        return None


def parse_ingredient(line: str) -> Ingredient:
    text = line.strip()
    for k, v in _FRACTIONS.items():
        text = text.replace(k, f" {v} ")
    text = re.sub(r"\s+", " ", text.replace("⁄", "/")).strip(" *-•·")
    raw, qty, unit = line, None, None
    times = _TIMES.match(text)
    m = None if times else _QTY.match(text)
    if times:
        qty, unit = int(times[1]) * (_number(times[2]) or 0), UNIT[times[3].lower()]
        text = re.sub(r"^(cans?|tins?|packs?|packets?|jars?|bags?|tubs?)\b\s*", "", text[times.end():], flags=re.I)
    if m:
        lo, hi = _number(m[1]), _number(m[2]) if m[2] else None
        qty = (lo + hi) / 2 if lo is not None and hi is not None and hi > lo else lo
        text = text[m.end():]
        pack = _PACK.match(text)
        rest_unit = re.match(r"(fl\.? oz|fluid ounces?)\b\.?\s*", text, re.I)
        if pack and qty is not None:
            size = _number(pack[1])
            u = UNIT.get(pack[2].rstrip(".").lower())
            if size and u:
                qty, unit = qty * size, u
                text = re.sub(r"^(cans?|tins?|packages?|pkgs?|jars?|bags?|box(es)?|containers?|bottles?)\b\.?\s*", "",
                              text[pack.end():], flags=re.I)
        elif rest_unit:
            unit, text = "fl oz", text[rest_unit.end():]
        else:
            text = re.sub(r"^(small|medium|large)\s+(?=(heads?|cloves?|slices?|bunch(es)?|stalks?|cans?|handfuls?)\b)", "", text, flags=re.I)
            w = re.match(r"([A-Za-z]+)\.?(?=\s|$|/)\s*", text)
            if w:
                token = w[1] if w[1] in ("T", "t") else w[1].lower()
                if token in UNIT:
                    unit, text = UNIT[token], text[w.end():]
    if qty is not None:  # "200g/7oz flour": the second amount repeats the first
        text = re.sub(rf"^/\s*{_NUM}\s*(fl\.? ?oz|[A-Za-z]+)\b\.?", "", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    # "skinless, boneless chicken thighs": skip leading segments that are only descriptions.
    parts = [_NOISE.sub(" ", p) for p in re.split(r",|;| - ", text)]
    name = next((p for p in parts if re.search(r"[A-Za-z\u00c0-\u024f]{2}", p)), "")
    name = re.sub(r"^\s*(cans?|tins?|packages?|jars?|bags?|containers?|bottles?)\s+", "", name, flags=re.I)
    name = re.sub(r"[^A-Za-z\u00c0-\u024f' -]", " ", name)
    return Ingredient(raw, qty, unit, re.sub(r"\s+", " ", name).strip(" -'").lower())


def parse_iso_minutes(value: str | None) -> int | None:
    """ISO-8601 duration ("PT1H30M") to minutes; None when missing or implausible."""
    if not value or not isinstance(value, str):
        return None
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:\d+S)?)?", value.strip().upper())
    if not m:
        return None
    d, h, mi = (int(x or 0) for x in m.groups())
    total = d * 1440 + h * 60 + mi
    return total if 0 < total <= 2880 else None


def parse_human_minutes(value: str | None) -> int | None:
    """ "1 hour 15 minutes", "30-40 min" to minutes. Ranges use the upper bound: a limit must hold."""
    if not value:
        return None
    text = value.lower()
    for k, v in _FRACTIONS.items():
        text = text.replace(k, f" {v} ")
    total, found = 0.0, False
    for a, b, unit in re.findall(rf"({_NUM})(?:\s*(?:-|–|to)\s*({_NUM}))?[\s-]*(days?|hours?|hrs?|h\b|minutes?|mins?|m\b)", text):
        n = _number(b or a)
        if n is None:
            continue
        found = True
        total += n * (1440 if unit[0] == "d" else 60 if unit[0] == "h" else 1)
    return int(round(total)) if found and 0 < total <= 2880 else None


def parse_servings(value: object) -> float | None:
    """ "Serves 4-6" -> 5. Yields counted in pieces ("24 cookies") are rejected: they are not servings."""
    if value is None:
        return None
    text = str(value).lower()
    if re.search(r"cookie|cup|loaf|loaves|dozen|muffin|piece|slice|quart|pint|ounce|gram|inch|ml\b|jar|ball|roll|bar", text):
        return None
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)[:2]]
    if not nums:
        return None
    n = sum(nums) / 2 if len(nums) == 2 and re.search(r"\d\s*(-|–|to|or)\s*\d", text) else nums[0]
    return n if 1 <= n <= 24 else None

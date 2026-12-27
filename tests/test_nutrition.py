"""Lines that once went wrong, checked against the shipped USDA table. Grams are worked out by hand."""
import pytest

from recipe_rag.nutrition import food_table


@pytest.mark.parametrize("line, food, grams", [
    ("2 x 400g cans cannellini beans, drained", "Beans, white", 800),
    ("2 (15 ounce) cans garbanzo beans", "Chickpeas", 850),
    ("2 (5 ounce) cans tuna in water, drained", "Fish, tuna", 283),
    ("4 cups previously cooked long grain rice", "Rice, white, long-grain, regular, enriched, cooked", 632),
    ("1 1/2 cups uncooked rice", "Rice, white, long-grain, regular, raw", 277),
    ("4 cups hot cooked thin spaghetti, cooked without salt", "Pasta, cooked", 496),
    ("2 salmon fillets", "Fish, salmon", 340),
    ("2 large eggs", "Egg, whole", 100),
    ("1 whole chicken", "Chicken", 900),
    ("1/2 cup oil for frying", "Oil", 10.9),
    ("1 (10.75 ounce) can condensed cream of chicken soup", "Soup, cream of chicken", 305),
])
def test_line(line, food, grams):
    got = food_table().compute([line], 1).lines[0]
    assert got["food"].startswith(food)
    assert got["grams"] == pytest.approx(grams, rel=0.01)


@pytest.mark.parametrize("line", ["1 tablespoon salt", "1 cup water", "1/4 teaspoon black pepper"])
def test_negligible(line):
    assert food_table().compute([line], 1).lines[0]["grams"] == 0


def test_no_value_when_a_main_ingredient_is_unknown():
    known = ["2 tbsp olive oil", "1 onion", "2 cloves garlic", "1 cup spinach", "1 tbsp butter"]
    assert food_table().compute(known, 4).kcal
    assert food_table().compute([*known, "2 lb unobtainium"], 4).kcal is None

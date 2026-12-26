import pytest

from recipe_rag.food_terms import diet_violations, has_ingredient, line_has, mentions_equipment, violations
from recipe_rag.pipeline import parse_constraints
from recipe_rag.units import parse_human_minutes, parse_ingredient, parse_iso_minutes, parse_servings


@pytest.mark.parametrize(("line", "qty", "unit", "name"), [
    ("1 1/2 cups fresh spinach, chopped", 1.5, "cup", "spinach"),
    ("1 (15-ounce) can black beans, drained", 15, "oz", "black beans"),
    ("½ teaspoon salt", 0.5, "tsp", "salt"),
    ("2-3 tablespoons olive oil", 2.5, "tbsp", "olive oil"),
    ("200g paneer", 200, "g", "paneer"),
    ("2 eggs", 2, None, "eggs"),
    ("14 oz. can tomatoes", 14, "oz", "tomatoes"),
    ("salt to taste", None, None, "salt"),
])
def test_ingredient_lines(line, qty, unit, name):
    i = parse_ingredient(line)
    assert (i.qty, i.unit, i.name) == (qty, unit, name)


def test_durations():
    assert parse_iso_minutes("PT1H30M") == 90
    assert parse_iso_minutes("PT") is None
    assert parse_iso_minutes("PT0M") is None
    assert parse_human_minutes("1 hour 15 minutes") == 75
    assert parse_human_minutes("30-40 min") == 40


def test_servings_reject_piece_yields():
    assert parse_servings("Serves 4-6") == 5
    assert parse_servings("4") == 4
    assert parse_servings("24 cookies") is None


def test_ingredient_matching_avoids_decoys():
    assert line_has("2 cups baby spinach", "spinach")
    assert has_ingredient(["3 scallions, sliced"], "green onion")
    assert not line_has("1 can coconut milk", "milk")
    assert not line_has("1 large eggplant", "egg")
    assert not line_has("2 tbsp peanut butter", "butter")
    assert not line_has("1 tsp nutmeg", "nut")


def test_diet_and_exclusions():
    assert diet_violations(["200 g chicken breast"], "vegetarian")
    assert not diet_violations(["2 cups vegetable broth", "1 cup milk"], "vegetarian")
    assert diet_violations(["1 cup milk"], "vegan")
    assert violations(["1/2 cup chopped walnuts"], "nuts")
    assert not violations(["1 cup rice flour"], "gluten")
    assert violations(["1 cup flour"], "gluten")


def test_equipment():
    assert mentions_equipment("Air-Fried Paneer", "air fryer")
    assert not mentions_equipment("Fried rice", "air fryer")


def test_question_parser_on_the_headline_request():
    c = parse_constraints("high-protein dinner, air fryer, under 30 minutes, I have paneer and spinach")
    assert (c.have, c.max_minutes, c.equipment, c.min_protein_g) == (["paneer", "spinach"], 30, "air fryer", 25.0)


@pytest.mark.parametrize(("question", "minutes"), [
    ("dinner in 1 hour 30 minutes", 90), ("under 1.5 hours", 90), ("lunch in half an hour", 30), ("30-minute dinner", 30), ("an hour max", 60)])
def test_question_time(question, minutes):
    assert parse_constraints(question).max_minutes == minutes


def test_question_negated_diet():
    assert parse_constraints("dinner, not vegetarian").diet is None


@pytest.mark.parametrize(("question", "have", "exclude"), [
    ("something with leftover rice but no dairy or nuts", ["rice"], ["dairy", "nuts"]),
    ("My kid is allergic to shellfish, dinner with cod", ["cod"], ["shellfish"]),
    ("gluten-free snack with peanut butter", ["peanut butter"], ["gluten"]),
    ("lunch, no garlic, I have lentils", ["lentil"], ["garlic"]),
    ("chicken dinner in no more than 20 minutes", ["chicken"], []),
])
def test_question_foods(question, have, exclude):
    c = parse_constraints(question)
    assert (c.have, c.exclude) == (have, exclude)


@pytest.mark.parametrize("line, food, uses", [
    ("1 lb chicken, cubed", "chicken", True), ("2 cups chicken broth", "chicken", False), ("1 cup chicken or beef stock", "chicken", False),
    ("1 cup uncooked spaghetti", "pasta", True), ("1 jar spaghetti sauce", "pasta", False), ("1 tbsp rice vinegar", "rice", False),
    ("4 hamburger buns, split", "ground beef", False), ("2 tbsp soy sauce", "soy sauce", True),
])
def test_products_of_a_food_are_not_the_food(line, food, uses):
    assert has_ingredient([line], food) is uses


@pytest.mark.parametrize("line, excluded, breaks", [
    ("2 cups chicken broth", "chicken", True), ("1 cup almond milk or dairy-free milk", "dairy", False), ("2 tbsp soy sauce", "gluten", True),
    ("1/4 cup breadcrumbs (gluten-free)", "gluten", False), ("6 teaspoons egg replacer", "egg", False),
])
def test_exclusions_on_products_and_substitutes(line, excluded, breaks):
    assert bool(violations([line], excluded)) is breaks

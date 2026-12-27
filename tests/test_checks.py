import math

import pytest

from recipe_rag.checks import admits_gap, failure_types, score
from recipe_rag.schema import Answer, Constraints, Option, Recipe, RunRecord

SOURCE = Recipe(id="or:1", title="Spinach Paneer", ingredients=["400 g paneer", "2 cups spinach", "2 tbsp olive oil"],
                total_minutes=25, servings=4)
ASK = Constraints(have=["paneer", "spinach"], max_minutes=30, min_protein_g=20)


def option(**kw) -> Option:
    base = dict(title="Spinach Paneer", recipe_id="or:1", ingredients=SOURCE.ingredients, servings=4, total_minutes=25,
                calories_kcal=370, protein_g=20.4, why="Uses both.")
    return Option(**{**base, **kw})


def record(*options, arm="rag", caveat=None) -> RunRecord:
    return RunRecord(qid="q1", question="?", arm=arm, model="m", answer=Answer(options=list(options), caveat=caveat), retrieved_ids=["or:1"])


@pytest.fixture
def run(foods):
    lookup = {"or:1": SOURCE}.get
    return lambda rec, c=ASK: score(rec, c, lookup, foods)


def test_reference_nutrition_by_hand(foods):
    n = foods.compute(SOURCE.ingredients, 4)
    assert n.kcal == pytest.approx((400 * 3.10 + 60 * 0.23 + 27 * 8.84) / 4)
    assert n.protein_g == pytest.approx((400 * 0.20 + 60 * 0.029) / 4)


def test_low_coverage_gives_no_reference(foods):
    assert foods.compute(["100 g paneer", "2 cups unobtainium"], 2).kcal is None


def test_head_noun_must_match(foods):
    assert foods.match("tomatoes").description.startswith("Tomatoes")
    assert foods.match("dragon fruit") is None


def test_good_answer_passes(run):
    row = run(record(option()))
    assert row["pass"] and row["grounded"] and row["kcal_ok"] and row["protein_ok"]
    assert row["protein_ape"] < 0.01
    assert failure_types(row) == []


def test_misreported_time_is_caught_from_the_source(run):
    row = run(record(option(total_minutes=10)), Constraints(max_minutes=20))
    assert row["time"] is False  # the recipe really takes 25 minutes
    assert row["grounded"] is False
    assert "silent_gap" in failure_types(row)


def test_plain_arm_is_checked_on_its_own_words(run):
    row = run(record(option(recipe_id=None, protein_g=60), arm="plain"))
    assert row["grounded"] is None and row["pass"]
    assert row["protein_ok"] is False


def test_one_option_ignoring_everything_fails_have(run):
    other = option(title="Omelette", recipe_id=None, ingredients=["2 eggs"], servings=1)
    assert run(record(option(), other))["have"] is False


def test_unasked_constraints_do_not_apply(run):
    row = run(record(option()), Constraints())
    assert row["time"] is row["have"] is row["diet"] is row["targets"] is None and row["pass"]


def test_empty_answer_fails(run):
    row = run(record(caveat="Nothing fits."))
    assert not row["pass"] and failure_types(row) == ["no_answer"]
    assert math.isnan(row["kcal_ape"])


@pytest.mark.parametrize("caveat, admits", [
    (None, False), ("All recipes meet the request and take no more than 30 minutes.", False), ("There are no mismatches.", False),
    ("The third recipe takes 40 minutes, which is more than you asked for.", True), ("None of the recipes use salmon.", True),
])
def test_reassurance_is_not_an_admission(caveat, admits):
    assert admits_gap(caveat) is admits


def test_dairy_words_that_do_not_say_milk_or_cheese():
    from recipe_rag.food_terms import diet_violations, has_ingredient, violations

    for line in ["2 tbsp half-fat crème fraîche", "1/4 cup Half-and-half", "25g gruyère, grated"]:
        assert violations([line], "dairy")
        assert diet_violations([line], "vegan")
        assert not diet_violations([line], "vegetarian")
    assert not violations(["1 onion, cut in half", "1 cup coconut milk"], "dairy")
    assert has_ingredient(["2 x 400g cans cannellini beans"], "white beans")

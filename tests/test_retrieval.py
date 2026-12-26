import numpy as np
import pandas as pd

from recipe_rag.corpus import usable
from recipe_rag.retrieval import Index
from recipe_rag.schema import Recipe

SOUP = Recipe(id="or:abc", title="Soup", ingredients=["1 onion", "2 carrots", "1 l water"], total_minutes=20, servings=2, url="https://x.org")


def test_an_id_without_its_prefix_still_finds_the_recipe():
    idx = Index(pd.DataFrame([SOUP.model_dump()]), np.zeros((1, 384), np.int8))
    assert idx.get("abc").id == idx.get("or:abc").id == "or:abc"
    assert idx.get("abd") is None


def test_sources_with_broken_ingredient_lists_stay_out():
    assert usable(SOUP)
    assert not usable(SOUP.model_copy(update={"source": "tastykitchen"}))

import json

import pandas as pd
import pytest

from recipe_rag.nutrition import FoodTable


@pytest.fixture(scope="session")
def foods() -> FoodTable:
    """Rounded USDA-like values, so expected results can be worked out by hand."""
    rows = [
        ("Spinach, raw", 23, 2.9, [["cup", 30.0]]),
        ("Cheese, white, queso blanco", 310, 20.0, [["cup, crumbled", 118.0]]),
        ("Egg, whole, raw, fresh", 143, 12.6, [["large", 50.0]]),
        ("Eggplant, raw", 25, 1.0, [["cup, cubes", 82.0]]),
        ("Oil, olive, salad or cooking", 884, 0.0, [["tablespoon", 13.5], ["tbsp", 13.5], ["cup", 216.0]]),
        ("Butter, salted", 717, 0.9, [["tbsp", 14.2]]),
        ("Peanut butter, smooth style, with salt", 600, 22.0, [["tbsp", 16.0]]),
        ("Tomatoes, red, ripe, raw, year round average", 18, 0.9, [["medium whole", 123.0]]),
        ("Soup, tomato, canned, condensed", 66, 1.5, [["cup", 250.0]]),
        ("Rutabagas, raw", 37, 1.1, [["medium", 386.0]]),
    ]
    return FoodTable(pd.DataFrame(
        [{"fdc_id": i, "description": d, "kcal": k, "protein": p, "portions": json.dumps(u)} for i, (d, k, p, u) in enumerate(rows)]))

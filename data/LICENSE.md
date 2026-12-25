# Data licenses

The code license (MIT) does not cover the data.

- **Open Recipes**, (c) 2013 Fictive Kin LLC and contributors, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  Source: https://github.com/fictivekin/openrecipes, via https://huggingface.co/datasets/napsternxg/openrecipes-20170107-061401-recipeitems
- **Wikibooks Cookbook**, by Wikibooks contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Source: https://en.wikibooks.org/wiki/Cookbook, via https://huggingface.co/datasets/gossminn/wikibooks-cookbook.
  Rows in `processed/recipes.parquet` whose `source` is `wikibooks` stay under CC BY-SA 4.0.
- **USDA FoodData Central, SR Legacy (April 2018)**, public domain, CC0 1.0. https://fdc.nal.usda.gov/

Changes made: records were filtered and cleaned, times and servings were parsed, and calories and protein per serving were added.
Every recipe keeps its source URL and license.

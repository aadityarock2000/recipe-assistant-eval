from recipe_rag.llm import parse_json, strict_schema
from recipe_rag.schema import Answer


def test_models_must_return_the_recipe_id_and_caveat():
    schema = strict_schema(Answer)
    assert "recipe_id" in schema["$defs"]["Option"]["required"]
    assert "caveat" in schema["required"]


def test_parse_json_tolerates_wrapping_text_but_not_bad_shape():
    assert parse_json('Sure: {"options": [], "caveat": null}', Answer) == Answer(options=[])
    assert parse_json('{"options": "none"}', Answer) is None
    assert parse_json("no json", Answer) is None

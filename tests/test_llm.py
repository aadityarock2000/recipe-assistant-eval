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


def test_quota_errors_stop_the_run_and_are_not_recorded_as_answers(monkeypatch, tmp_path):
    from recipe_rag import config, experiment, llm

    (tmp_path / "manifest.json").write_text('{"index_version": "v"}')
    monkeypatch.setattr(config, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(experiment, "load_questions", lambda *a: [{"qid": f"q{i}", "question": "?"} for i in range(5)])

    def quota(*args, **kwargs):
        raise llm.LLMUnavailable("quota")

    monkeypatch.setattr(experiment, "answer", quota)
    out = tmp_path / "answers.jsonl"
    experiment.run(["m"], ("plain",), None, 1, out)
    assert out.read_text() == ""


def test_merge_keeps_saved_rows_and_prefers_new_ones(monkeypatch, tmp_path):
    import json

    from recipe_rag import config, experiment

    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(experiment, "load_questions", lambda: [{"qid": "q1"}, {"qid": "q2"}])

    def row(qid, text):
        return json.dumps({"qid": qid, "arm": "rag", "model": "m", "text": text}) + "\n"

    (tmp_path / "shards").mkdir()
    (tmp_path / "answers.jsonl").write_text(row("q1", "old") + row("q2", "old"))
    (tmp_path / "shards" / "answers-m-0.jsonl").write_text(row("q2", "new"))
    experiment.merge(tmp_path / "shards")
    assert [json.loads(x)["text"] for x in (tmp_path / "answers.jsonl").read_text().splitlines()] == ["old", "new"]

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_api import QUESTION, client, empty, key, study  # noqa: F401

from recipe_rag import config, labels, pipeline, report

VIEWS = Path(__file__).resolve().parents[1] / "app" / "views"


@pytest.fixture(autouse=True)
def fresh_caches():
    st.cache_resource.clear()
    st.cache_data.clear()


def page(name: str) -> AppTest:
    at = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    return "\n".join(str(x.value) for kind in ("markdown", "caption", "info", "warning", "success", "text", "code") for x in at.get(kind)).replace("\\", "")


def search(at: AppTest) -> AppTest:
    at = next(b for b in at.button if b.label == "Find recipes").click().run()
    assert not at.exception, at.exception
    return at


def write_items(root: Path, n: int = 40) -> list[dict]:
    items = labels.sample()[:n]
    labels.ITEMS.write_text("".join(json.dumps(x) + "\n" for x in items))
    return items


@pytest.mark.parametrize("name", ["try_it", "results", "failures", "label"])
def test_missing_files_give_one_line(empty, name):  # noqa: F811
    assert "Missing:" in text(page(name))


def test_entry_point_opens_on_try_it(study):  # noqa: F811
    at = AppTest.from_file(str(VIEWS.parent / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception and at.title[0].value == "Recipe assistant"


def test_filters_follow_the_question(study):  # noqa: F811
    at = page("try_it")
    s = at.session_state
    assert (s["max_minutes"], s["min_protein"], s["equipment"], s["have"]) == (30, 25, "air fryer", "paneer, spinach")
    at.text_input(key="question").set_value("vegan soup without nuts, under 600 calories").run()
    assert (s["max_minutes"], s["max_kcal"], s["diet"], s["exclude"]) == (0, 600, "vegan", "nuts") and s["equipment"] == "any"


def test_retrieval_only_without_a_key(study):  # noqa: F811
    out = text(search(page("try_it")))
    assert "no language model set up" in out
    assert "Air Fryer Spinach Paneer" in out and "creativecommons.org/licenses/by/3.0" in out
    assert "Pass]: Within the time limit" in out and "Pass]: Recipe text mentions: air fryer" in out


def test_written_answer_uses_the_adjusted_filters(study, key, monkeypatch):  # noqa: F811
    prompts = []
    fake = pipeline.complete
    monkeypatch.setattr(pipeline, "complete", lambda *a, **k: prompts.append(a[2]) or fake(*a, **k))
    at = page("try_it")
    at.slider(key="max_minutes").set_value(20).run()
    out = text(search(at))
    assert '"max_minutes":20' in prompts[0]
    assert "Uses both and is quick." in out and "Fail]: Within the time limit" in out


def test_limits_fall_back_to_retrieval(study, key, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DAILY_LLM_CALLS", "1")
    at = search(page("try_it"))
    assert "Uses both" in text(at)
    out = text(search(at))
    assert "daily limit" in out and "Saved from the study" in out
    at.session_state["llm_calls"] = 10
    assert "allowed per visit" in text(search(at))


def test_model_failure_falls_back(study, key, monkeypatch):  # noqa: F811
    def broken(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(pipeline, "complete", broken)
    out = text(search(page("try_it")))
    assert "did not respond" in out and "secret" not in out and "Air Fryer Spinach Paneer" in out


def test_results_before_and_after_labels(study):  # noqa: F811
    report.build()
    at = page("results")
    assert "Pending human labels" in text(at) and len(at.dataframe[0].value) == 5
    assert len(at.get("plotly_chart")) == 4

    items = write_items(study)
    df = pd.read_parquet(config.SCORES).set_index(["qid", "arm"])
    rows = "".join(f"{x['item_id']},{df.loc[(x['qid'], x['arm']), 'pass']},\n" for x in items)
    for labeler in ("main", "second"):
        (labels.DIR / f"{labeler}.csv").write_text("item_id,passed,note\n" + rows)
    report.build()
    at = page("results")
    assert "Kappa between two people: 1.00" in text(at)
    assert at.metric[0].label.endswith("(TPR)")


def test_failure_browser_filters(study):  # noqa: F811
    at = page("failures")
    out = text(at)
    assert "Failed checks:" in out and "LLM judge:" in out and "Use: paneer, spinach" in out
    at.selectbox[1].select("no_answer").run()
    assert not at.exception and "No answers from this setup" in text(at)


def test_labeling_is_blind_and_saves_each_label(study):  # noqa: F811
    items = write_items(study)
    at = page("label")
    out = text(at)
    assert not any(x in out for x in ("rag", "fake-model", "LLM judge", *(i["item_id"] for i in items)))
    at.text_area[0].set_value('time, "wrong"').run()
    at.button(key="fail").click().run()
    assert not at.exception
    saved = labels.load("main")
    assert saved.passed.tolist() == [False] and saved.note.tolist() == ['time, "wrong"']
    assert f"1 of {len(items)}" in at.get("progress")[0].proto.text

    next(b for b in at.button if b.label == "Redo the last item").click().run()
    at.button(key="pass").click().run()
    assert labels.load("main").passed.tolist() == [True]


def test_second_labeler_sees_only_the_subset(study, monkeypatch):  # noqa: F811
    monkeypatch.setattr(labels, "SECOND_N", 3)
    write_items(study)
    at = page("label")
    at.radio[0].set_value("second").run()
    for _ in range(3):
        at.button(key="pass").click().run()
    assert "All items are labeled." in text(at)
    assert len(labels.load("second")) == 3 and not (labels.DIR / "main.csv").exists()


def test_label_page_needs_the_flag(study, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(st, "navigation", lambda pages: seen.append([p.title for p in pages]) or type("Nav", (), {"run": lambda self: None})())
    for value in ("0", "1"):
        monkeypatch.setenv("LABELING", value)
        AppTest.from_file(str(VIEWS.parent / "streamlit_app.py")).run()
    assert "Label" not in seen[0] and "Label" in seen[1]


def test_question_is_the_first_example(study):  # noqa: F811
    assert page("try_it").text_input(key="question").value == QUESTION

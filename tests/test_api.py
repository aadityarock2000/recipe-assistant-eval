"""API tests on a tiny synthetic study. The builder here is also used by test_app.py."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from recipe_rag import config, experiment, labels, llm, nutrition, pipeline, report, retrieval  # noqa: E402
from recipe_rag.schema import ARMS, Answer, Option, Recipe, RunRecord  # noqa: E402

MODEL = "fake-model"
QUESTION = "High-protein dinner, air fryer, under 30 minutes, I have paneer and spinach"
BY, SA = "CC BY 3.0", "CC BY-SA 4.0"
RECIPES = [
    Recipe(id="or:1", title="Air Fryer Spinach Paneer", ingredients=["400 g paneer", "2 cups spinach", "2 tbsp olive oil"], servings=3,
           instructions="Cook in the air fryer.", total_minutes=25, source="example-blog", url="https://example.com/1", license=BY),
    Recipe(id="or:2", title="Slow Spinach Eggs", ingredients=["4 eggs", "2 cups spinach", "1 tbsp butter"], servings=2,
           instructions="Bake in the oven.", total_minutes=60, source="example-blog", url="https://example.com/2", license=BY),
    Recipe(id="wb:3", title="Tomato Salad", ingredients=["4 tomatoes", "1 tbsp olive oil", "1 cup spinach"], servings=2,
           instructions="Toss.", total_minutes=10, source="wikibooks", url="https://example.org/3", license=SA),
]


class FakeEmbedder:
    def query_embed(self, texts):
        return [np.eye(384)[0] for _ in texts]

    def embed(self, texts, batch_size=64):
        return self.query_embed(texts)


class FakeReranker:
    def rerank(self, query, docs):
        return [-i for i, _ in enumerate(docs)]


def build_study(root: Path, foods, questions: int = 30) -> None:
    """Write a complete study under root: index, questions, answers, scores, judge verdicts and labels."""
    rng = random.Random(1)
    for d in ("data/processed", "data/eval", "data/labels", "results"):
        (root / d).mkdir(parents=True, exist_ok=True)
    frame = []
    for r in RECIPES:
        n = foods.compute(r.ingredients, r.servings)
        frame.append(r.model_copy(update={"kcal": n.kcal, "protein_g": n.protein_g, "nutrition_coverage": n.coverage}))
    pd.DataFrame([r.model_dump() for r in frame]).to_parquet(root / "data/processed/recipes.parquet")
    vectors = np.zeros((len(frame), 384), dtype=np.int8)
    vectors[:, 0] = [120, 110, 100]
    np.save(root / "data/processed/embeddings.npy", vectors)
    pd.DataFrame([{"fdc_id": f.fdc_id, "description": f.description, "kcal": f.kcal, "protein": f.protein,
                   "portions": json.dumps(f.portions)} for f in foods.foods]).to_parquet(root / "data/processed/fdc_foods.parquet")
    (root / "data/processed/manifest.json").write_text(json.dumps({"index_version": "fixture", "recipes": len(frame)}))
    (root / "prices.json").write_text(json.dumps(
        {"as_of": "2026-01-01", "source": "fixture", "usd_per_million_tokens": {MODEL: {"input": 1.0, "output": 2.0}}}))

    gold = {"have": ["paneer", "spinach"], "max_minutes": 30, "min_protein_g": 20}
    qs = [{"qid": f"q{i:03d}", "question": f"{QUESTION}, version {i}", "gold": gold, "n_feasible": int(i % 7 > 0)} for i in range(questions)]
    (root / "data/eval/questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    answers, verdicts = [], []
    for a, arm in enumerate(ARMS):
        for q in qs:
            good = rng.random() < 0.3 + 0.14 * a
            r = frame[0] if good else frame[1]
            o = Option(title=r.title, recipe_id=None if arm == "plain" else r.id, ingredients=r.ingredients, servings=r.servings,
                       total_minutes=r.total_minutes, calories_kcal=r.kcal * (1.5 if a in (0, 1, 3) else 1), protein_g=r.protein_g, why="It fits.")
            answers.append(RunRecord(qid=q["qid"], question=q["question"], arm=arm, model=MODEL, answer=Answer(options=[o]),
                                     retrieved_ids=[] if arm == "plain" else ["or:1", "or:2"], cost_usd=0.001 * (1 + a / 3), latency_s=1 + a / 2))
            verdicts.append({"qid": q["qid"], "arm": arm, "model": MODEL, "judge_pass": good if rng.random() < 0.9 else not good,
                             "critique": "The time is over the limit."})
    (root / "results/answers.jsonl").write_text("".join(x.model_dump_json() + "\n" for x in answers))
    (root / "results/judge.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))


def use_root(monkeypatch, root: Path) -> None:
    for name, value in vars(config).copy().items():
        if isinstance(value, Path) and value.is_relative_to(ROOT):
            monkeypatch.setattr(config, name, root / value.relative_to(ROOT))
    monkeypatch.setattr(labels, "DIR", root / "data/labels")
    monkeypatch.setattr(labels, "ITEMS", root / "data/labels/items.jsonl")
    # These functions bound their default paths at import.
    load = {f: getattr(experiment, f) for f in ("load_questions", "load_answers")}
    for module in (experiment, report, labels):
        monkeypatch.setattr(module, "load_questions", lambda path=root / "data/eval/questions.jsonl": load["load_questions"](path))
        monkeypatch.setattr(module, "load_answers", lambda path=root / "results/answers.jsonl": load["load_answers"](path))


def fake_models(monkeypatch, foods) -> None:
    monkeypatch.setattr(retrieval, "_embedder", FakeEmbedder)
    monkeypatch.setattr(retrieval, "_reranker", FakeReranker)
    monkeypatch.setattr(nutrition.FoodTable, "load", classmethod(lambda cls: foods))
    monkeypatch.setattr(report, "retrieval_metrics", lambda: {})


def fake_complete(model, system, user, kind, use_cache=True):
    r = RECIPES[0]
    reply = Answer(options=[Option(title=r.title, recipe_id=r.id, ingredients=r.ingredients, servings=r.servings, total_minutes=25,
                                   calories_kcal=560, protein_g=27, why="Uses both and is quick.")])
    return llm.Reply(reply, "", 1000, 200, 1.2, 0.0014)


@pytest.fixture
def empty(tmp_path, monkeypatch, foods):
    """No data and no key."""
    use_root(monkeypatch, tmp_path)
    fake_models(monkeypatch, foods)
    for name in ("LLM_API_KEY", "GEMINI_API_KEY", "LABELING", "DAILY_LLM_CALLS"):
        monkeypatch.delenv(name, raising=False)
    retrieval.index.cache_clear()
    nutrition.food_table.cache_clear()
    yield tmp_path
    retrieval.index.cache_clear()
    nutrition.food_table.cache_clear()


@pytest.fixture
def study(empty, foods):
    build_study(empty, foods)
    experiment.rescore(config.ANSWERS, config.SCORES)
    return empty


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(config, "GEN_MODEL", MODEL)
    monkeypatch.setitem(llm.PRICES, MODEL, {"input": 1.0, "output": 2.0})
    monkeypatch.setattr(pipeline, "complete", fake_complete)


@pytest.fixture
def client(monkeypatch, tmp_path):
    from api import main
    from app import shared

    shared._saved.cache_clear()
    monkeypatch.setattr(main, "cap", shared.DailyCap(limit=2, path=tmp_path / "calls.db"))
    return TestClient(main.app)


def test_without_data(empty, client):
    assert client.get("/health").json() == {"status": "no index", "index_version": None, "recipes": 0, "llm_configured": False}
    assert client.get("/recipes/search", params={"q": "eggs"}).status_code == 503
    assert client.get("/results").status_code == 404


def test_search_needs_no_key(study, client):
    r = client.get("/recipes/search", params={"q": "dinner", "have": ["paneer", "spinach"], "max_minutes": 30})
    assert r.status_code == 200
    assert r.json()[0]["id"] == "or:1" and r.json()[0]["license"] == BY
    assert "or:2" not in [x["id"] for x in r.json()]  # over the time limit, which is never relaxed


@pytest.mark.parametrize("params", [{}, {"q": "x" * 301}, {"q": "x", "equipment": "laser"}, {"q": "x", "have": ["y" * 41]}, {"q": "x", "limit": 21}])
def test_search_rejects_bad_input(study, client, params):
    assert client.get("/recipes/search", params=params).status_code == 422


def test_ask_without_key(study, client):
    r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]


def test_ask_scores_the_answer_and_stops_at_the_cap(study, key, client):
    r = client.post("/ask", json={"question": QUESTION})
    body = r.json()
    assert r.status_code == 200, body
    assert body["constraints"]["have"] == ["paneer", "spinach"]
    assert body["checks"]["pass"] is True and body["checks"]["time"] is True
    assert body["sources"][0]["url"] == "https://example.com/1"
    late = client.post("/ask", json={"question": QUESTION, "arm": "rag", "constraints": {"max_minutes": 10}}).json()
    assert late["checks"]["time"] is False and late["checks"]["have"] is None
    capped = client.post("/ask", json={"question": QUESTION})
    assert capped.status_code == 429
    assert capped.json()["detail"]["saved_example"]["answer"]["options"]


def test_cap_survives_a_restart_and_fails_closed(tmp_path):
    from app.shared import DailyCap

    path = tmp_path / "calls.db"
    assert [DailyCap(2, path).take() for _ in range(4)] == [True, True, False, False]
    path.write_bytes(b"not a database, and long enough to be rejected as one" * 40)
    assert DailyCap(2, path).take() is False


def test_ask_rejects_bad_input_and_hides_provider_errors(study, key, client, monkeypatch):
    assert client.post("/ask", json={"question": "x" * 301}).status_code == 422
    assert client.post("/ask", json={"question": "x", "constraints": {"have": ["y" * 41]}}).status_code == 422

    def broken(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(pipeline, "complete", broken)
    r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 502 and "secret" not in r.text


def test_results(study, client):
    report.build()
    assert len(client.get("/results").json()["setups"]) == 5

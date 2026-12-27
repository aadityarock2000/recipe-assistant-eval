# Recipe RAG, measured

Ask for a "high-protein dinner, air fryer, under 30 minutes, I have paneer and spinach" and get options grounded in openly licensed recipes.
This repository measures how well that works, which parts help, and what they cost.

**[Try the live app](https://recipe-assistant-eval.streamlit.app/)**

## Results

<!-- results:start -->
The experiment has not been run yet.
<!-- results:end -->

<!-- findings:start -->
<!-- findings:end -->

## How it works

```mermaid
flowchart LR
  Q[Question] --> P[Parse limits<br/>rules, no LLM]
  P -->|plain LLM| G[Generate<br/>structured JSON]
  P --> R[Retrieve<br/>bge-small, exact search]
  R -->|basic RAG| G
  R -->|USDA setup| N[Calories and protein<br/>from USDA table]
  R -->|reranker setups| X[Cross-encoder<br/>30 down to 5]
  X --> G
  X -->|full setup| N
  N --> G
  G --> C[Code checks]
  G --> J[LLM judge]
  C --> S[Paired statistics]
  J --> H[Correction from<br/>human labels]
  H --> S
```

Every setup is a path through the same [LangGraph graph](src/recipe_rag/pipeline.py), so shared steps are identical.

| Part | Where |
|---|---|
| Recipe index: 28,336 recipes | [corpus.py](src/recipe_rag/corpus.py) |
| USDA nutrition calculator | [nutrition.py](src/recipe_rag/nutrition.py) |
| Test set: 280 questions, 40 unanswerable on purpose | [questions.py](src/recipe_rag/questions.py), [questions.jsonl](data/eval/questions.jsonl) |
| Code checks and failure types | [checks.py](src/recipe_rag/checks.py) |
| Judge and human labels | [judge.py](src/recipe_rag/judge.py), [labels.py](src/recipe_rag/labels.py) |
| Power, McNemar, kappa, judge correction | [stats.py](src/recipe_rag/stats.py) |
| CI gates | [gate.py](src/recipe_rag/gate.py), [ci.yml](.github/workflows/ci.yml) |
| App and API | [app/](app), [api/](api) |

[DECISIONS.md](DECISIONS.md) explains each major choice, the alternatives and the weak points.

## Run it yourself

```bash
uv venv --python 3.12 && uv pip install -e '.[app,eval,dev]'
streamlit run app/streamlit_app.py        # search, results and failures; no key needed
uvicorn api.main:app                      # API docs at /docs
pytest
python -m recipe_rag.experiment score     # re-score the saved answers
python -m recipe_rag.report               # rebuild the tables above
python -m recipe_rag.experiment mlflow && mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Written answers use the Gemini API: set `GEMINI_API_KEY` and `GEN_MODEL`. Any other OpenAI-compatible endpoint works through `LLM_BASE_URL`
and `LLM_API_KEY`. The model needs an entry in `prices.json`.
The study used llama.cpp; `scripts/serve.sh` starts it. Editing `experiment/run.json` and pushing it runs the whole study on GitHub's runners.

### Label answers

```bash
python -m recipe_rag.labels sample        # once, after an experiment
LABELING=1 streamlit run app/streamlit_app.py
```

Labels go to `data/labels/main.csv`, and the second labeler's to `second.csv`. Then run `python -m recipe_rag.report`.

## Data and licenses

Recipes come from [Open Recipes](https://github.com/fictivekin/openrecipes) (CC BY 3.0) and the
[Wikibooks Cookbook](https://en.wikibooks.org/wiki/Cookbook) (CC BY-SA 4.0). Nutrition comes from
[USDA FoodData Central](https://fdc.nal.usda.gov/) (CC0). Details are in [data/LICENSE.md](data/LICENSE.md). The code is MIT.
Nutrition values are estimates, not dietary advice.

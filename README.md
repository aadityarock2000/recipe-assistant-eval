# Recipe RAG, measured

Ask for a "high-protein dinner, air fryer, under 30 minutes, I have paneer and spinach" and get options grounded in openly licensed recipes.
This repository measures how well that works, which parts help, and what they cost.

**[Try the live app](https://recipe-assistant-eval.streamlit.app/)**

## Results

<!-- results:start -->
Protein and calorie errors compare what the answer states with a USDA calculation. The USDA setups are shown that calculation, so their near-zero error means they copy it correctly.

| Setup | Model | All constraints met (95% CI) | Judge pass, corrected | Protein error, median | Calorie error, median | Copied facts intact | USD per 1,000 | p50 latency |
|---|---|---|---|---|---|---|---|---|
| Plain LLM | qwen3-1.7b | 54% (48% to 60%) | pending labels | 43% | 32% | no source | 3.17 | 53.9 s |
| Basic RAG | qwen3-1.7b | 8% (5% to 12%) | pending labels | 39% | 38% | 71% (66% to 76%) | 4.64 | 90.2 s |
| RAG + USDA lookup | qwen3-1.7b | 10% (7% to 14%) | pending labels | 2% | 0% | 77% (72% to 82%) | 4.75 | 93.4 s |
| RAG + reranker | qwen3-1.7b | 16% (13% to 21%) | pending labels | 36% | 36% | 74% (69% to 79%) | 4.39 | 87.8 s |
| **RAG + filters + reranker + USDA** (pick) | qwen3-1.7b | 84% (80% to 88%) | pending labels | 1% | 0% | 80% (75% to 84%) | 4.48 | 87.8 s |
| Plain LLM | qwen3-4b | 68% (62% to 73%) | pending labels | 38% | 44% | no source | 2.30 | 36.0 s |
| Basic RAG | qwen3-4b | 20% (15% to 25%) | pending labels | 32% | 48% | 94% (90% to 96%) | 6.31 | 126.2 s |
| RAG + USDA lookup | qwen3-4b | 19% (15% to 24%) | pending labels | 2% | 0% | 94% (90% to 96%) | 6.82 | 139.9 s |
| RAG + reranker | qwen3-4b | 27% (22% to 32%) | pending labels | 31% | 44% | 92% (88% to 95%) | 6.25 | 129.3 s |
| RAG + filters + reranker + USDA | qwen3-4b | 85% (81% to 89%) | pending labels | 1% | 0% | 94% (90% to 96%) | 6.82 | 140.2 s |

| Comparison | Model | Difference (95% CI) | Only first passes / only second | McNemar p, Holm | Status |
|---|---|---|---|---|---|
| Basic RAG vs Plain LLM | qwen3-1.7b | -46 pts (-52 to -40) | 3 / 132 | <0.001 | primary |
| RAG + USDA lookup vs Basic RAG | qwen3-1.7b | +2 pts (-0 to +4) | 6 / 1 | 0.125 | primary |
| RAG + reranker vs Basic RAG | qwen3-1.7b | +9 pts (+4 to +13) | 33 / 9 | <0.001 | primary |
| RAG + filters + reranker + USDA vs Basic RAG | qwen3-1.7b | +76 pts (+71 to +81) | 214 / 0 | <0.001 | exploratory |
| RAG + filters + reranker + USDA vs Plain LLM | qwen3-1.7b | +30 pts (+24 to +36) | 96 / 11 | <0.001 | exploratory |
| Basic RAG vs Plain LLM | qwen3-4b | -48 pts (-54 to -41) | 10 / 144 | <0.001 | primary |
| RAG + USDA lookup vs Basic RAG | qwen3-4b | -0 pts (-3 to +2) | 7 / 8 | 1.000 | primary |
| RAG + reranker vs Basic RAG | qwen3-4b | +7 pts (+2 to +12) | 39 / 19 | 0.024 | primary |
| RAG + filters + reranker + USDA vs Basic RAG | qwen3-4b | +66 pts (+60 to +71) | 184 / 0 | <0.001 | exploratory |
| RAG + filters + reranker + USDA vs Plain LLM | qwen3-4b | +18 pts (+12 to +24) | 66 / 16 | <0.001 | exploratory |

Does the ranking depend on how strict the pass rule is? Retrieval precision is the share of the 5 supplied recipes that meet every limit, on answerable questions (RAGAS, ID-based).

| Setup | Model | Main rule | First option only | Time limit ignored | Retrieval precision |
|---|---|---|---|---|---|
| Plain LLM | qwen3-1.7b | 54% | 60% | 56% | none |
| Basic RAG | qwen3-1.7b | 8% | 31% | 27% | 15% |
| RAG + USDA lookup | qwen3-1.7b | 10% | 32% | 30% | 15% |
| RAG + reranker | qwen3-1.7b | 16% | 41% | 43% | 24% |
| RAG + filters + reranker + USDA | qwen3-1.7b | 84% | 87% | 84% | 86% |
| Plain LLM | qwen3-4b | 68% | 73% | 69% | none |
| Basic RAG | qwen3-4b | 20% | 30% | 37% | 15% |
| RAG + USDA lookup | qwen3-4b | 19% | 29% | 38% | 15% |
| RAG + reranker | qwen3-4b | 27% | 38% | 48% | 24% |
| RAG + filters + reranker + USDA | qwen3-4b | 85% | 89% | 85% | 86% |

Failure types, answers affected out of 280 (qwen3-1.7b). One answer can have several.

| Failure type | Plain LLM | Basic RAG | RAG + USDA lookup | RAG + reranker | RAG + filters + reranker + USDA |
|---|---|---|---|---|---|
| No usable answer | 10 | 1 | 0 | 0 | 0 |
| Over the time limit | 18 | 171 | 165 | 153 | 0 |
| Ignores ingredients on hand | 8 | 95 | 94 | 32 | 19 |
| Contains an excluded or off-diet ingredient | 17 | 54 | 52 | 53 | 1 |
| Misses the protein or calorie target | 90 | 108 | 104 | 95 | 32 |
| Calories or protein off by more than 25% | 222 | 244 | 0 | 242 | 0 |
| Changes or invents recipe facts | n/a | 80 | 64 | 72 | 56 |
| Fails a constraint without saying so | 46 | 18 | 13 | 29 | 1 |
<!-- results:end -->

<!-- findings:start -->
### What this shows

1. **Adding basic RAG made answers worse.** It scored 46 to 48 points below the same model with no retrieval. Similarity search finds recipes about the
   right food but ignores limits: only 15% of the recipes it supplied met the request, and small models pass on what they are given.
2. **Filtering is what fixes it.** Applying the time, diet, ingredient and nutrition limits before ranking lifts supplied recipes that fit to 86%, and answers to 84-85%.
   A reranker alone adds 7 to 9 points. USDA numbers alone add no detectable gain in constraints met, but they make the stated nutrition match the reference.
3. **The small model is enough once retrieval is right.** The 1.7B model with the full setup is statistically tied with the 4B model, at about two thirds of the cost.
   It does change recipe facts more often (80% of answers copied intact, against 94%), so the 4B model is safer where exact copying matters.

**What goes wrong, from reading 100 answers.** These codes are a machine-written draft that a person has not reviewed yet ([notes](data/eval/error_analysis.csv)).

| Main cause | Answers | Example |
|---|---|---|
| Claims a limit is met when it is not | 34, all with RAG | "The total time is 45 minutes, which is under 30 minutes" |
| Offers recipes it admits do not fit | 19 | Three dairy recipes for a dairy-free request, each labeled "not allowed" |
| Wrong nutrition | 16 | 190 kcal stated for a four-egg quiche that computes to 481 |
| Misleading caveat | 6 | Says a shrimp fried rice "does not include rice" |
| Implausible or duplicate recipes | 5, all plain LLM | Half a cup of cinnamon in an apple crisp |
| Other: no full match in the index, unsuitable dish, unreadable output, strict check | 9 | Side dishes offered as a main course |
| No problem found | 11, all full setup | |

### Limits

- **The filters and the checks share the same rules,** so part of the full setup's lead is by construction. It was also added as an exploratory comparison.
- **The plain LLM is flattered.** Its recipes have no source, so its cooking times are its own claims.
- **Only small open models were tested** (Qwen3 1.7B and 4B). Larger models may ignore bad recipes better.
- **The LLM judge disagrees, and nobody has checked it yet.** It was asked whether a home cook would be well served, which the code checks do not cover.
  On the 1.7B model it also prefers the full setup to the plain LLM (40% against 29%). On the 4B model it prefers the plain LLM (52% against 35%).
  Some of its reasons are plainly wrong, such as "cheese is not vegetarian", so its raw scores stay out of the table until human labels show how far to trust it.
  Until then, "best" here means best at meeting stated limits, not best overall.
- **Questions are generated from templates,** so differences between setups are more reliable than absolute rates.
- **Cost and latency** come from shared CPU runners and are comparisons, not production figures.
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

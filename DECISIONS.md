# Decisions

Each entry gives the choice, what else was considered, why, and what would change my mind.
The last section lists weak points an interviewer is likely to press on.

## 1. Data: Open Recipes plus the Wikibooks Cookbook

**Choice.** [Open Recipes](https://github.com/fictivekin/openrecipes) (CC BY 3.0, 173,278 records, January 2017 dump) for scale. The
[Wikibooks Cookbook](https://huggingface.co/datasets/gossminn/wikibooks-cookbook) (CC BY-SA 4.0, 3,895 records) for full instructions.

| Alternative | Why not |
|---|---|
| RecipeNLG (2.2M) | Its terms allow only non-commercial research and education |
| Food.com and Allrecipes scrapes on Kaggle | Uploaders do not clearly hold the rights they grant |
| open-recipe-corpus (CC BY-SA) | English text is machine-translated from Polish; no paneer and no air fryer recipes |

**Costs.** Open Recipes leaves out instructions on purpose and links to the publisher, so equipment can only be read from titles and
descriptions. The dump dates from 2017, so air fryer recipes barely exist in it. The assistant should say so rather than pretend.
The CC BY grant covers the database as its maintainers published it. The app links to every source page and shows its license.

**Filter.** A recipe stays only if it has a time, a serving count, named ingredients, and at least 80% of its ingredient lines resolve to
grams of a USDA food. Without those fields an answer cannot be checked. 28,336 recipes remain, 559 of them from Wikibooks. It also biases the
index toward well-structured recipes.

**Tasty Kitchen is left out (7,525 recipes that passed every other filter).** Its records lost the place of any ingredient without an amount, so later names sit beside
the wrong quantity: "3 Tablespoons Sea Salt" in a pie, "1 whole Salt". At least 20% of its recipes had an implausible amount, against 0 to 3% in the
other sources. The offset changes inside a recipe, so it cannot be repaired by a rule. See section 18 for how this was found.

## 2. USDA lookup: a local SR Legacy table, not the API

**Choice.** 7,793 foods from FoodData Central SR Legacy (CC0), stored as a 230 KB file, with matching rules in `nutrition.py`.

- **Why local.** It is reproducible, free, has no rate limit and needs no key. SR Legacy also has household portions ("1 cup = 30 g"), which
  volume conversion needs. It is frozen at 2018, which is fine for spinach.
- **Why not Branded Foods.** Millions of noisy labels make matching worse, not better.
- **Matching.** An alias table covers common foods, then a word-overlap match that must contain the head noun. Embedding search was
  rejected because it returns something for every input. A wrong food is worse than no food.
- **No silent gaps.** If an ingredient of 40 g or more per serving matches no USDA food, the recipe gets no nutrition value and stays out of the index.
- **Known approximations.** Raw weights except for grains given as cooked, no cooking losses, all marinade counted as eaten, a tenth of frying oil
  absorbed, fixed weights for counted items such as a salmon fillet (170 g). SR Legacy has no paneer, so queso blanco stands in.

## 3. Test set: 280 questions, gold first

**Choice.** Constraints are drawn first and the wording is generated from them in six styles, so labels are right by construction.
The rule-based parser was finished after I had seen this wording, and it recovers every gold constraint. Real users will phrase things it
misses, so the filtered setup is measured with a small advantage.

240 questions have at least one strictly matching recipe. 40 have none, to test honesty.

**Alternative.** Real user queries would be better, but there are no users yet. Synthetic wording is cleaner than real wording, so
absolute pass rates are probably optimistic. Differences between setups are more trustworthy, because all setups see the same questions.

## 4. Sample size

McNemar's test depends on the pairs that disagree, so power needs two inputs: the difference to detect and the share of discordant pairs.

| Difference | Discordant share | n for 80% power, alpha 0.05 | n at alpha 0.05/3 |
|---|---|---|---|
| 10 points | 20% | 168 | 215 |
| 10 points | 25% | 207 | 272 |
| 10 points | 30% | 249 | 325 |
| 12 points | 30% | 172 | 227 |

280 covers a 10-point difference at 25% discordance even at the strictest Holm step for three comparisons. A 5-point difference is out
of reach at this size, so "no significant difference" here never means "the same". Power is computed exactly (`stats.mcnemar_power`) and
checked against simulation in the tests.

## 5. Code checks before any LLM judge

If a rule can be written as code, it is free, instant and has no judge error. Code covers time, ingredients on hand, exclusions, diet,
nutrition targets, copied facts and numeric error. The judge gets only what code cannot settle: does the meal suit the request, does the
equipment work, are the explanations true, are gaps admitted.

When an option cites a real recipe, checks use the source recipe and not the model's copy. A model that shortens a 60-minute recipe to 25
minutes fails the time check.

## 6. Primary endpoint

**Choice.** One yes or no per question: a usable answer that breaks none of the stated limits code can verify.

**Why nutrition accuracy is separate.** The reference is my USDA calculator. The USDA setups are shown that calculator's output, so their
error is low by design. That is a fair test of "does the model copy the number", not of "is the number true". Putting it in the primary
endpoint would hand those setups the win.

**Why grounding is separate.** The plain LLM has no source to be faithful to. Scoring it zero would decide the comparison in advance.

**Biases that remain, both in favour of the plain LLM.** Its times are its own claims, while the RAG setups are held to the recipe's real time.
It also tends to give fewer options, and one bad option fails an answer. Two sensitivity versions are reported beside the endpoint: one ignores the
time limit, one scores only the first option.

## 7. Setups: change one thing at a time

| Setup | Adds |
|---|---|
| Plain LLM | nothing |
| Basic RAG | top 5 recipes by embedding similarity |
| RAG + USDA lookup | computed calories and protein beside the same 5 recipes |
| RAG + reranker | cross-encoder picks 5 from 30 |
| RAG + filters + reranker + USDA | limits parsed by rules and applied as filters first |

The first four are the requested experiment. Basic RAG has no filters because that is what a first version usually looks like. The fifth is
what the app uses. It was designed before the run but sits outside the three primary comparisons, so its results are labeled exploratory.

## 8. Statistics

- **McNemar's exact test**, not a two-sample test. Each question is its own control, which removes question difficulty from the noise. The
  exact form is safe when few pairs disagree.
- **Intervals.** Wilson for rates, because Wald fails near 0 and 1. Agresti-Min for paired differences. Bootstrap over questions for medians.
- **Holm** across the three primary comparisons within a model. It is never weaker than Bonferroni. Exploratory comparisons are corrected
  separately and labeled.
- **Picking a setup.** The cheapest one whose Holm-adjusted test against the best is not significant. "Tied" means not separated by 280
  questions. It is not an equivalence claim; that would need a pre-set margin and a TOST.

## 9. Judge validation

The judge is a measuring instrument with its own error. TPR is how often it passes what a person passes, TNR how often it fails what a
person fails. Agreement alone misleads when most answers pass, so kappa is reported too.

**Correction.** Rogan-Gladen: `true rate = (judged rate + TNR - 1) / (TPR + TNR - 1)`. The interval carries uncertainty from both the judged
answers and the labeled ones, so a small labeled set gives an honestly wide interval. If the judge is no better than chance, the code
returns nothing.

**Alternative.** Prediction-powered inference makes fewer assumptions, because it does not need TPR and TNR to be the same for every setup.
Rogan-Gladen is easier to explain and shows its inputs. If the judge favours one setup, both need labels from each setup, which is why the
labeling sample is balanced across setups.

**Second labeler.** 50 items, chosen at random. Human kappa is the ceiling: a judge cannot be expected to agree with me more than another
person does. The setup is hidden from labelers.

## 10. Models: open weights on CI runners

**Choice.** Qwen3 1.7B and 4B write the answers and Qwen3 8B judges them. All are Apache-2.0, pinned by file revision and served by llama.cpp on
free GitHub runners. No API key is involved.

**Why.** The study costs nothing to repeat, anyone can reproduce it, and CI can run a live eval on every change without a secret. Two sizes give
the cost curve a second dimension.

**Cost of this choice.** Small models make more mistakes than large hosted ones, so absolute pass rates do not carry over to them. Whether the
ranking of setups carries over is untested. The judge shares a family with the writers and may share their blind spots, which is one more reason to
correct its scores with human labels.

**Hosted models.** The code speaks the OpenAI protocol and points at Gemini by default, with the key read from `GEMINI_API_KEY`. No hosted model has
been run in this study, so no result here says anything about one. Adding one needs a key and its price in `prices.json`. A quota error stops a run
and is never recorded as a failed answer, which would bias the comparison.

**Cost metric.** Machine time multiplied by a list price for a similar 4-core server, assuming the machine is always busy. All setups for a
question run on the same runner, so differences between runners cancel out in comparisons.

## 11. LangGraph

The five setups are paths through one graph, so shared steps are the same code. That is what makes the comparison fair.
A plain function would also work at this size. LangGraph earns its place through explicit routing, a graph that can be drawn, and room for
a retry or clarification loop. No agent loop is used, because it would add cost and variance without a tested benefit.

## 12. Retrieval

- **bge-small, 384 dimensions, int8.** Small enough for a free host. It runs on ONNX, so there is no PyTorch in the app.
- **Exact search in NumPy, no vector database.** Scanning tens of thousands of vectors takes milliseconds. A database would add a service
  to run without changing any result. Past roughly a million recipes I would revisit this.
- **Relaxation order.** If too few recipes match, equipment goes first, then nutrition targets, then ingredients on hand. Time, exclusions and diet
  are never relaxed: someone may be allergic.

## 13. RAGAS for retrieval only

ID-based context precision and recall need no LLM. RAGAS answer metrics are LLM judges with someone else's prompt and no validation on this
task, so they are not used. Relevance here is code-defined: a recipe is relevant if it meets every gold limit. Recall at 5 is reported only for
questions with five or fewer relevant recipes, because otherwise its ceiling is below 1.

## 14. MLflow

Each setup is one MLflow run with per-question assessments, which makes comparing two runs question by question easy. `results/*.jsonl` stay in
Git as the source of truth, so the README can be rebuilt without a tracking server.

## 15. CI

1. **Lint and tests**, with nutrition values worked out by hand.
2. **Offline gate.** Re-scores saved answers. If a code change moves a published number, CI fails until the report is rebuilt.
   It also fails if retrieval precision drops by more than 3 points.
3. **Live gate.** 60 fresh answers from the smallest model, tested against the saved ones as pairs. It fails only on a significant drop, because
   a fixed threshold on 60 questions would fail at random. It catches collapses, not small regressions.

## 16. Refreshing the index

A weekly job compares upstream revisions and does nothing if they match. If one changed, it rebuilds the index and runs the offline gate. Only an
index that passes is committed to `main`. If published numbers or retrieval quality move, the job fails and the old index stays, because a new
index can change results and someone should look first. Both sources change rarely, and Open Recipes is effectively finished.
Reading Wikibooks directly would give more frequent updates and is the natural next step.

## 17. Hosting

Streamlit Community Cloud: free, deploys from GitHub, wakes on visit. The public app has no language model behind it by default. It shows filtered
and reranked recipes live, plus every saved answer from the study. Adding a hosted key turns on written answers, with three limits: 10 answers per visit,
100 per day across all visitors (`DAILY_LLM_CALLS`), and a token limit per answer. When a limit is hit, the app shows matching recipes and a
saved study answer to a similar question. If the counter cannot be read, no call is made. The counter lives on the host's disk and is lost if the
host is rebuilt, so the provider's own spending limit should be set too.

## 18. What reading the answers changed

**The first full run** (2,800 answers) was thrown away after a sample of its answers was read next to their check results. Four problems came out,
none of which a passing test suite had shown:

| Problem | Effect | Fix |
|---|---|---|
| Tasty Kitchen quantities shifted by a line | Wrong USDA values in at least a fifth of the second-largest source | Source removed |
| Models copied the recipe id without its `or:` prefix (42% of options for basic RAG on the 4B model) | Scored as ungrounded, and checked on the model's claimed time instead of the real one | Both forms resolve to the recipe |
| "Chicken broth" counted as chicken, "rice vinegar" as rice | 35% of the recipes counted as containing chicken had only a product of it | Products no longer count as the food |
| "Spaghetti" not counted as pasta, "hamburger buns" counted as ground beef, soy sauce not counted as gluten | Wrong verdicts in both directions | Matching rules extended |

**The second run failed a closer reading too.** Reading 100 of its answers showed a tuna and white bean salad with 1 g of protein. The nutrition calculator had four faults:

| Fault | Example | Fix |
|---|---|---|
| Multiplied weights read as counts | "2 x 400g cans" became two items of unknown weight | Parsed as 800 g |
| Main ingredients without a USDA match were skipped, as long as 80% of the lines matched (11% of recipes) | Two cans of garbanzo beans counted as nothing | More names covered; otherwise no value is given |
| A line was ignored if it mentioned water or salt | "Tuna in water", "spaghetti, cooked without salt" | Only the food itself is tested |
| Cooked grains counted as raw | "4 cups cooked rice" at three times its calories | Cooked entries used |

Protein moved by more than 25% in 14% of recipes. Re-scoring the second run with the fixed calculator changed no pass rate by more than about one point, so
the comparisons were robust to it. The study was still run a third time, because the wrong values were also shown to the models and to visitors.
All 280 questions kept their wording. The published results are from the third run.

After the first run, the index and test set were rebuilt and every answer was generated again. The new questions come from the same generator and seed, and 261 of 280
have the same wording as before. The checks were therefore changed after seeing results. Each fix is a rule about food or ids, applied to every setup alike, with
a test, and not chosen for its effect on a comparison. Earlier runs remain in the Git history: the first at commit `09428a1`, the second at `9255fb9`.

**Reading the third run** found two gaps in the word lists: crème fraîche and half-and-half were not treated as dairy, and cannellini beans were not
treated as white beans. Both are fixed in the checks and the live app. Of 2,800 answers, one changed from pass to fail and none the other way, so nothing was
rerun. The answers in the third run were still generated with the old dairy list. The test set stays as it was during the run, so question q120 (tuna and
white beans) is labeled unanswerable although one recipe now fits it.

**Error analysis status.** `data/eval/error_analysis.csv` codes 100 answers, 10 per setup and model, with one main cause each. The codes and notes are a
machine-written draft (`coder` = "AI draft") and have not been reviewed by a person. Counts from it are a guide to what to fix, not a measured rate.

## Weak points to know before an interview

- **"Does your judge agree that the full setup is best?"** Not on the 4B model. The uncorrected judge passes the plain LLM 52% of the time and the full
  setup 35%. On the 1.7B model it agrees with the code checks (29% against 40%). The judge makes visible mistakes, but so might the narrow pass rule:
  it does not see whether a dish is appealing or suits the meal. The human labels decide which is right, so this is the first thing to finish.
- **"Did a person read those 100 answers?"** Not yet, unless the `coder` column says so. Review and correct the draft before quoting its counts.

- **"Your questions are synthetic."** Yes. Differences between setups hold up better than absolute rates.
- **"Your nutrition reference is your own code."** Yes, and reading answers exposed real faults in it (section 18). It is tested by hand on small cases, but it has not been compared with laboratory values
  or publisher labels.
- **"Your relevance labels use the same rules as your filters."** Yes, so high precision for the filtered setup is partly by construction.
  Retrieval metrics compare the unfiltered setups fairly.
- **"The strict pass rule punishes giving three options."** It does. One bad option fails the answer, because a user may cook that one.
- **"Why not equivalence testing?"** The question was which cheap setup is good enough to ship. A TOST with a margin agreed in advance would be the
  next study.

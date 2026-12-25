import streamlit as st
from shared import CHECK_LABELS, source_of
from ui import esc, load_index, read_jsonl, read_parquet, require, show_option

from recipe_rag import config
from recipe_rag.checks import FAILURE_TYPES, failure_types
from recipe_rag.schema import ARM_LABELS, RunRecord

GOLD_LABELS = {
    "have": "Use", "exclude": "Avoid", "max_minutes": "Max minutes", "equipment": "Equipment", "diet": "Diet",
    "min_protein_g": "Min protein, g", "max_calories": "Max calories", "meal": "Meal",
}

st.title("Failure browser")
st.write("Real answers from the study that failed at least one check.")
require(config.SCORES, config.ANSWERS, config.QUESTIONS, what="No scored answers yet. Run the experiment first.")

rows = read_parquet(config.SCORES).to_dict("records")
setups = list(dict.fromkeys((r["arm"], r["model"]) for r in rows))
left, right = st.columns(2)
arm, model = left.selectbox("Setup", setups, format_func=lambda s: f"{ARM_LABELS[s[0]]}, {s[1]}")
kind = right.selectbox("Failure type", [None, *FAILURE_TYPES], format_func=lambda t: FAILURE_TYPES.get(t, "Any failure"))

types = {r["qid"]: failure_types(r) for r in rows if (r["arm"], r["model"]) == (arm, model)}
hits = [q for q, t in types.items() if (kind in t if kind else t)]
st.caption(f"{len(hits)} of {len(types)} answers match.")
if not hits:
    st.info("No answers from this setup failed this way.")
    st.stop()

questions = {q["qid"]: q for q in read_jsonl(config.QUESTIONS)}
answers = {r["qid"]: r for r in read_jsonl(config.ANSWERS) if (r["arm"], r["model"]) == (arm, model)}
qid = st.selectbox("Question", hits, format_func=lambda q: questions[q]["question"] if q in questions else q)
if qid not in questions or qid not in answers:
    st.info("The scores do not match the saved answers. Score the answers again.")
    st.stop()
row, rec = next(r for r in rows if (r["qid"], r["arm"], r["model"]) == (qid, arm, model)), RunRecord(**answers[qid])

st.markdown(f"**Question:** {esc(rec.question)}")
gold = questions[qid]["gold"]
st.markdown("**What the answer had to meet:** " + "; ".join(
    f"{GOLD_LABELS.get(k, k)}: {esc(', '.join(v) if isinstance(v, list) else v)}" for k, v in gold.items()))
if questions[qid].get("n_feasible") == 0:
    st.caption("No recipe in the index meets all of these. A good answer says so.")
st.markdown("**Failure types:** " + "; ".join(FAILURE_TYPES[t] for t in types[qid]))
# Parquet can return numpy booleans or None, so identity tests are not enough.
failed = [CHECK_LABELS[c] for c in CHECK_LABELS if row.get(c) is not None and row[c] == False]  # noqa: E712
st.markdown("**Failed checks:** " + ("; ".join(failed) or "none"))
verdict = next((j for j in read_jsonl(config.RESULTS / "judge.jsonl")
                if (j["qid"], j["arm"], j["model"]) == (qid, arm, model)), None)
if verdict:
    word = {True: "pass", False: "fail"}.get(verdict["judge_pass"], "no verdict")
    st.markdown(f"**LLM judge:** {word}. {esc(verdict['critique'])}")

st.subheader("Answer")
if rec.answer is None:
    st.info("The model gave no readable answer." + (f" Error: {rec.error}" if rec.error else ""))
    st.stop()
if rec.answer.caveat:
    st.warning(f"Caveat: {esc(rec.answer.caveat)}")
indexed = config.RECIPES.exists() and config.EMBEDDINGS.exists() and config.FDC_FOODS.exists()
if indexed:
    load_index()
if not rec.answer.options:
    st.info("The model suggested no recipes.")
for option in rec.answer.options:
    if indexed or rec.arm == "plain":
        show_option(option, source_of(option) if indexed else None)
    else:
        show_option(option, None, no_source="The recipe index is not on this machine, so the source link is missing.")

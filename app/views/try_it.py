import logging

import streamlit as st
from shared import (
    MAX_FOOD_TEXT,
    MAX_QUESTION,
    DailyCap,
    as_option,
    llm_problem,
    option_checks,
    recipe_checks,
    retrieve,
    saved_example,
    score_record,
    source_of,
)
from ui import esc, load_index, require, show_option

from recipe_rag import config
from recipe_rag.food_terms import EQUIPMENT
from recipe_rag.pipeline import answer, parse_constraints
from recipe_rag.schema import ARM_LABELS, ARMS, Constraints

SESSION_LIMIT = 10
MAX_MINUTES, MAX_PROTEIN, MAX_KCAL = 480, 100, 2000
EXAMPLES = [
    "High-protein dinner, air fryer, under 30 minutes, I have paneer and spinach",
    "Vegan lunch under 500 calories, I have chickpeas and tomato",
    "Slow cooker chicken, no dairy, at least 30 g protein",
]


@st.cache_resource
def daily_cap() -> DailyCap:
    return DailyCap()


def seed_filters() -> None:
    """Set every control from the question. A limit beyond a slider's range is shown as no limit."""
    c, s = parse_constraints(st.session_state.question), st.session_state
    s.max_minutes = c.max_minutes if c.max_minutes and c.max_minutes <= MAX_MINUTES else 0
    s.min_protein = int(min(c.min_protein_g or 0, MAX_PROTEIN))
    s.max_kcal = int(c.max_calories) if c.max_calories and c.max_calories <= MAX_KCAL else 0
    s.diet, s.equipment = c.diet or "any", c.equipment or "any"
    s.have, s.exclude = ", ".join(c.have)[:MAX_FOOD_TEXT], ", ".join(c.exclude)[:MAX_FOOD_TEXT]


def use_example(text: str) -> None:
    st.session_state.question = text
    seed_filters()


def foods(text: str) -> list[str]:
    return [x.strip().lower() for x in text.split(",") if x.strip()]


def written_answer(question: str, arm: str, constraints: Constraints):
    """(record, None) on success, or (None, reason) when the page should fall back to retrieval."""
    if llm_problem():
        return None, "This site has no language model set up, so you see matching recipes and a saved example answer."
    if st.session_state.get("llm_calls", 0) >= SESSION_LIMIT:
        return None, f"You have used the {SESSION_LIMIT} written answers allowed per visit. Here are matching recipes and a saved example."
    if not daily_cap().take():
        return None, "The site has reached its daily limit for written answers. It resets at midnight UTC. Here are matching recipes and a saved example."
    st.session_state.llm_calls = st.session_state.get("llm_calls", 0) + 1
    try:
        rec = answer(question, arm, constraints=constraints)
    except Exception:
        logging.exception("answer failed")
        return None, "The language model did not respond. Here are matching recipes and a saved example instead."
    if rec.answer is None:
        return None, "The language model's reply could not be read. Here are matching recipes and a saved example instead."
    return rec, None


def show_result(r: dict) -> None:
    constraints, rec = r["constraints"], r["rec"]
    st.divider()
    st.markdown(f"**Results for:** {esc(r['question'])}")
    if rec is None:
        st.info(r["note"])
        st.caption("Filtered, ranked recipes from the index. Calories and protein are computed from the ingredients with USDA data.")
        if not r["recipes"]:
            st.warning("No recipe fits. Time, diet and excluded ingredients are never relaxed, so try loosening one of those.")
        for recipe in r["recipes"]:
            show_option(as_option(recipe), recipe, recipe_checks(recipe, constraints))
        if saved := saved_example(r["question"]):
            st.subheader("Example of a written answer")
            st.caption(f"Saved from the study, for a similar question: \"{esc(saved.question)}\" It may break limits you set. Model: {saved.model}.")
            if saved.answer.caveat:
                st.warning(f"What it could not satisfy: {esc(saved.answer.caveat)}")
            for option in saved.answer.options:
                show_option(option, source_of(option))
        return
    st.caption(f"{ARM_LABELS[rec.arm]}. Model: {rec.model}. Cost: ${rec.cost_usd:.4f}. Time: {rec.latency_s:.1f} s.")
    if rec.answer.options:
        met = score_record(rec, constraints)["pass"]
        st.markdown("Overall code check: " + (":green[Pass]" if met else ":red[Fail]") + ". Equipment is not part of this check.")
    else:
        st.warning("The assistant found nothing that fits.")
    if rec.answer.caveat:
        st.warning(f"What it could not satisfy: {esc(rec.answer.caveat)}")
    for option in rec.answer.options:
        show_option(option, source_of(option), option_checks(option, rec, constraints))


st.title("Recipe assistant")
st.write("Ask for a meal. Answers come from openly licensed recipes, and code checks each one against your limits.")
require(config.RECIPES, config.EMBEDDINGS, config.FDC_FOODS, what="The recipe index has not been built yet.")

if "question" not in st.session_state:
    use_example(EXAMPLES[0])
st.caption("Examples")
for i, text in enumerate(EXAMPLES):
    st.button(text, key=f"example_{i}", on_click=use_example, args=(text,))
st.text_input("What do you want to cook?", key="question", max_chars=MAX_QUESTION, on_change=seed_filters)

st.caption("Filters are read from your question. Adjust them here. Editing the question resets them.")
a, b, c = st.columns(3)
a.slider("Max minutes (0 = no limit)", 0, MAX_MINUTES, key="max_minutes")
b.slider("Min protein per serving, g", 0, MAX_PROTEIN, key="min_protein")
c.slider("Max calories per serving (0 = no limit)", 0, MAX_KCAL, step=10, key="max_kcal")
a.selectbox("Diet", ["any", "vegetarian", "vegan"], key="diet")
b.selectbox("Equipment", ["any", *EQUIPMENT], key="equipment")
c.selectbox("Setup", list(reversed(ARMS)), format_func=ARM_LABELS.get, key="arm",
            help="The five setups compared in the study. Only the first one filters recipes by your limits before the model sees them.")
d, e = st.columns(2)
d.text_input("Ingredients to use, separated by commas", key="have", max_chars=MAX_FOOD_TEXT)
e.text_input("Ingredients to avoid, separated by commas", key="exclude", max_chars=MAX_FOOD_TEXT)

if st.button("Find recipes", type="primary"):
    s = st.session_state
    question = s.question.strip()
    if not question:
        st.warning("Type what you want to cook first.")
        st.stop()
    wanted = Constraints(have=foods(s.have), exclude=foods(s.exclude), max_minutes=s.max_minutes or None,
                         equipment=None if s.equipment == "any" else s.equipment, diet=None if s.diet == "any" else s.diet,
                         min_protein_g=s.min_protein or None, max_calories=s.max_kcal or None)
    load_index()
    with st.spinner("Looking for recipes"):
        record, reason = written_answer(question, s.arm, wanted)
        s.result = {"question": question, "constraints": wanted, "rec": record, "note": reason,
                    "recipes": [] if record else retrieve(question, wanted)}
if "result" in st.session_state:
    show_result(st.session_state.result)

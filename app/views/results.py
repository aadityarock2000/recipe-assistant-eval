import json

import charts
import pandas as pd
import streamlit as st
from shared import CHECK_LABELS
from ui import require

from recipe_rag import config
from recipe_rag.schema import ARM_LABELS

SUMMARY = config.RESULTS / "summary.json"


def pct(value: float | None) -> float | None:
    return None if value is None else value * 100


def interval(d: dict | None, rate: str = "rate") -> str:
    return "n/a" if not d or d.get(rate) is None else f"{d[rate]:.0%} ({d['lo']:.0%} to {d['hi']:.0%})"


def results_table(setups: list[dict], pick: str) -> None:
    rows = [{
        "Setup": s["label"] + (" (pick)" if s["key"] == pick else ""), "Model": s["model"],
        "Pass rate": pct(s["pass"]["rate"]), "95% CI": interval(s["pass"]).partition("(")[2].rstrip(")"),
        "Protein error": pct(s["protein_ape"]["value"]), "Calorie error": pct(s["kcal_ape"]["value"]),
        "Facts copied": None if s["arm"] == "plain" else pct(s["checks"]["grounded"]["rate"]),
        "USD per 1,000": s["cost_per_1k_usd"], "p50 latency": s["latency_p50_s"], "p95 latency": s["latency_p95_s"],
    } for s in setups]
    percent = st.column_config.NumberColumn(format="%.0f%%")
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        **dict.fromkeys(["Pass rate", "Facts copied"], percent),
        "Protein error": st.column_config.NumberColumn(format="%.0f%%", help="Median error against USDA"),
        "Calorie error": st.column_config.NumberColumn(format="%.0f%%", help="Median error against USDA"),
        "USD per 1,000": st.column_config.NumberColumn(format="$%.2f", help="Cost of 1,000 answers"),
        "p50 latency": st.column_config.NumberColumn(format="%.1f s"),
        "p95 latency": st.column_config.NumberColumn(format="%.1f s")})


def judge_section(labels: dict, setups: list[dict]) -> None:
    st.subheader("LLM judge")
    q = labels["quality"]
    if not q:
        st.info(f"Pending human labels: {labels['n_main']} of {labels['n_items']} done. "
                "The judge is not trusted, and no corrected rate is shown, until it has been compared with a person.")
    else:
        cols = st.columns(3)
        cols[0].metric("Passes it agrees with (TPR)", f"{q['tpr']:.0%}")
        cols[0].caption(f"95% CI {q['tpr_lo']:.0%} to {q['tpr_hi']:.0%}, n = {q['n_pos']}")
        cols[1].metric("Fails it agrees with (TNR)", f"{q['tnr']:.0%}")
        cols[1].caption(f"95% CI {q['tnr_lo']:.0%} to {q['tnr_hi']:.0%}, n = {q['n_neg']}")
        cols[2].metric("Kappa, judge vs person", "n/a" if q["kappa"] is None else f"{q['kappa']:.2f}")
        if q["kappa_lo"] is not None:
            cols[2].caption(f"95% CI {q['kappa_lo']:.2f} to {q['kappa_hi']:.2f}")
    k = labels["human_kappa"]
    st.write(f"Kappa between two people: {k['kappa']:.2f} ({k['lo']:.2f} to {k['hi']:.2f}), n = {k['n']}." if k and k["kappa"] is not None
             else f"Kappa between two people: pending, {labels['n_second']} second labels so far.")
    judged = [s for s in setups if s["judge"]]
    if judged:
        st.dataframe(pd.DataFrame([{
            "Setup": s["label"], "Model": s["model"], "Raw judge pass rate": interval(s["judge"]["raw"]),
            "Corrected (95% CI)": interval(s["judge"]["corrected"]) if s["judge"]["corrected"] else "pending human labels",
        } for s in judged]), hide_index=True)


st.title("Results")
require(SUMMARY, what="No results yet. Run the experiment and the report first.")
data = json.loads(SUMMARY.read_text())
setups, frontier = data["setups"], data["frontier"]
by_key = {s["key"]: s for s in setups}
pick, best = by_key[frontier["pick"]], by_key[frontier["best"]]

st.write(f"{data['n_questions']} questions, asked of every setup. An answer passes if it meets every checkable limit the user stated.")
st.markdown(f"**Pick: {pick['label']}** on {pick['model']}. " + (
    "It has the highest pass rate, and no cheaper setup was statistically tied with it." if pick is best else
    f"It is the cheapest setup the paired test could not separate from the best, {best['label']} on {best['model']}. "
    "That is not proof the two are equal."))
results_table(setups, frontier["pick"])

models = list(dict.fromkeys(s["model"] for s in setups))
model = st.selectbox("Model for the charts below", models, index=models.index(pick["model"])) if len(models) > 1 else models[0]
shown = [s for s in setups if s["model"] == model]

st.subheader("Pass rate by setup")
st.caption("Dots are pass rates, lines are 95% confidence intervals. Blue is the pick.")
st.plotly_chart(charts.pass_rates(shown, frontier["pick"]), theme=None, key="forest")

st.subheader("Paired comparisons")
pairs = [x for x in data["contrasts"] if x["model"] == model]
if pairs:
    st.caption("Same questions, two setups. Right of zero favors the first one named. Blue comparisons were chosen before seeing results; "
               "gray ones are exploratory. The p value is McNemar's exact test with Holm's correction.")
    st.plotly_chart(charts.contrasts(pairs), theme=None, key="contrasts")
    st.dataframe(pd.DataFrame([{
        "Comparison": f"{ARM_LABELS[x['a']]} vs {ARM_LABELS[x['b']]}",
        "Difference, points (95% CI)": f"{x['diff'] * 100:+.0f} ({x['lo'] * 100:+.0f} to {x['hi'] * 100:+.0f})",
        "Only first passes": x["a_only"], "Only second passes": x["b_only"],
        "Holm p": "<0.001" if x["p_holm"] < 0.001 else f"{x['p_holm']:.3f}",
        "Status": "primary" if x["primary"] else "exploratory"} for x in pairs]), hide_index=True)
else:
    st.info("No paired comparisons for this model.")

st.subheader("Cost and latency against quality")
st.caption("Up and to the left is better. Blue is the pick. Vertical lines are 95% confidence intervals.")
left, right = st.columns(2)
left.plotly_chart(charts.tradeoff(shown, frontier["pick"], "cost_per_1k_usd", "USD per 1,000 answers", "USD per 1,000"), theme=None, key="cost")
right.plotly_chart(charts.tradeoff(shown, frontier["pick"], "latency_p50_s", "Median latency, seconds", "s"), theme=None, key="latency")

judge_section(data["human_labels"], setups)

st.subheader("Failure types")
st.caption("Number of answers with each failure. One answer can have several.")
st.dataframe(pd.DataFrame([{"Failure type": name, **{
    s["label"]: "n/a" if t == "ungrounded" and s["arm"] == "plain" else str(data["failures"][s["key"]][t]) for s in shown}}
    for t, name in data["failure_types"].items()]), hide_index=True)
with st.expander("Pass rate for each check, and retrieval quality"):
    st.dataframe(pd.DataFrame([{"Check": CHECK_LABELS[c], **{s["label"]: interval(s["checks"][c]) for s in shown}}
                               for c in shown[0]["checks"]]), hide_index=True)
    retrieval = [s for s in shown if s["retrieval"]]
    if retrieval:
        st.dataframe(pd.DataFrame([{"Setup": s["label"], "Context precision at 5": interval(s["retrieval"]["precision_at_5"], "value"),
                                    "Context recall at 5": interval(s["retrieval"]["recall_at_5"], "value")} for s in retrieval]), hide_index=True)
st.caption(f"Index {data['index']['index_version']}, {data['index']['recipes']:,} recipes. Prices as of {data['prices']['as_of'] or 'an unrecorded date'}.")

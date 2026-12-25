"""Labeling sheet. Shows only the question, the answer and the rubric, so the labeler stays blind."""
import csv
import hashlib

import streamlit as st
from ui import read_jsonl, require

from recipe_rag import config, labels
from recipe_rag.judge import RUBRIC

ITEMS = config.DATA / "labels" / "items.jsonl"


def save(path, item_id: str, passed: bool) -> None:
    """Append one row. labels.load keeps the last row per item, so a redo replaces the earlier label."""
    note = " ".join(st.session_state.pop(f"note_{item_id}", "").split())
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["item_id", "passed", "note"])
        writer.writerow([item_id, "true" if passed else "false", note])
    st.session_state.last_item = (path.name, item_id)
    st.session_state.pop("redo", None)


def redo() -> None:
    st.session_state.redo = st.session_state.last_item


st.title("Label")
require(ITEMS, what="No items to label yet. Run: python -m recipe_rag.labels sample.")
labeler = st.radio("Labeler", ["main", "second"], horizontal=True, format_func={"main": "Main labeler", "second": "Second labeler"}.get)
path = ITEMS.parent / f"{labeler}.csv"
# items.jsonl assigns setups in a repeating cycle, so file order would hint at the setup.
items = {x["item_id"]: (x["question"], x["shown"]) for x in sorted(
    read_jsonl(ITEMS), key=lambda x: hashlib.sha256(x["item_id"].encode()).hexdigest()) if labeler == "main" or x.get("second") is True}
if not items:
    st.info("There are no items for this labeler.")
    st.stop()
done = set(labels.load(labeler)["item_id"]) & set(items)
st.progress(len(done) / len(items), text=f"{len(done)} of {len(items)} labeled")
if path.exists():
    st.download_button("Download labels as CSV", path.read_bytes(), file_name=path.name, mime="text/csv")

last, again = st.session_state.get("last_item"), st.session_state.get("redo")
if last and last[0] == path.name and not again:
    st.button("Redo the last item", on_click=redo)
current = again[1] if again and again[0] == path.name else next((i for i in items if i not in done), None)
if current is None:
    st.success("All items are labeled.")
    st.stop()

question, shown = items[current]
left, right = st.columns([3, 2])
with left:
    st.markdown("**Question**")
    st.text(question)
    st.markdown("**Answer**")
    st.code(shown, language=None, wrap_lines=True)
with right:
    st.markdown("**Rubric**")
    st.text(RUBRIC)
    st.text_area("Note (optional)", key=f"note_{current}", max_chars=500)
    yes, no = st.columns(2)
    yes.button("Pass", key="pass", on_click=save, args=(path, current, True), width="stretch")
    no.button("Fail", key="fail", on_click=save, args=(path, current, False), width="stretch")

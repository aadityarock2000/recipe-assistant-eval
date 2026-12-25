"""Entry point. Run from the repo root: streamlit run app/streamlit_app.py"""
import os

import streamlit as st

# recipe_rag.config reads the environment on import, so secrets go in before any page is loaded.
if st.secrets.load_if_toml_exists():
    for name, value in st.secrets.items():
        if isinstance(value, str | int | float):
            os.environ.setdefault(name, str(value))

os.environ.setdefault("LLM_ATTEMPTS", "2")  # each retry can cost money, and visitors should not wait

st.set_page_config(page_title="Recipe assistant, measured", layout="wide")
pages = [
    st.Page("views/try_it.py", title="Try it", default=True),
    st.Page("views/results.py", title="Results"),
    st.Page("views/failures.py", title="Failure browser"),
]
if os.environ.get("LABELING") == "1":
    pages.append(st.Page("views/label.py", title="Label"))
st.navigation(pages).run()

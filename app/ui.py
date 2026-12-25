"""Streamlit helpers shared by the pages."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from shared import LICENSE_URLS

from recipe_rag import config
from recipe_rag.nutrition import food_table
from recipe_rag.retrieval import Index, index
from recipe_rag.schema import Option, Recipe


def esc(text: object) -> str:
    """Recipe and model text is untrusted: show it literally, never as Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>$~:&])", r"\\\1", re.sub(r"\s+", " ", str(text)))


def require(*paths: Path, what: str) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        names = ", ".join(str(p.relative_to(config.ROOT)) for p in missing)
        st.info(f"{what} Missing: {names}.")
        st.stop()


@st.cache_resource(show_spinner="Loading the recipe index")
def load_index() -> Index:
    food_table()
    return index()


@st.cache_data(show_spinner=False)
def _jsonl(path: str, mtime: float) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def read_jsonl(path: Path) -> list[dict]:
    return _jsonl(str(path), path.stat().st_mtime) if path.exists() else []


@st.cache_data(show_spinner=False)
def _parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_parquet(path: Path) -> pd.DataFrame:
    return _parquet(str(path), path.stat().st_mtime)


def attribution(r: Recipe) -> str:
    publisher = "Wikibooks Cookbook contributors" if r.source == "wikibooks" else f"{esc(r.source)}, via Open Recipes"
    title = f"[{esc(r.title)}](<{r.url}>)" if re.fullmatch(r"https?://[^\s<>]+", r.url) else esc(r.title)
    terms = f"[{r.license}]({LICENSE_URLS[r.license]})" if r.license in LICENSE_URLS else esc(r.license or "license unknown")
    return f"Source: {title} by {publisher}. License: {terms}. Text cleaned and nutrition added for this project."


def _number(value: float | None, unit: str) -> str:
    return "not given" if value is None else f"{value:,.0f} {unit}"


def show_option(option: Option, source: Recipe | None, checks: list[tuple[str, bool | None]] | None = None,
                no_source: str = "No source recipe matches this one, so its facts cannot be traced.") -> None:
    with st.container(border=True):
        st.markdown(f"#### {esc(option.title)}")
        minutes, protein, calories, serves = st.columns(4)
        minutes.metric("Time", _number(option.total_minutes, "min"))
        protein.metric("Protein per serving", _number(option.protein_g, "g"))
        calories.metric("Calories per serving", _number(option.calories_kcal, "kcal"))
        serves.metric("Serves", f"{option.servings:g}")
        if option.why and source and source.kcal is not None:
            st.caption(f"USDA values for the source recipe: {source.protein_g:.0f} g protein, {source.kcal:.0f} kcal per serving.")
        if option.why:
            st.markdown(f"**Why:** {esc(option.why)}")
        left, right = st.columns([3, 2])
        left.markdown("**Ingredients**\n\n" + "\n".join(f"- {esc(x)}" for x in option.ingredients))
        if checks is not None:
            words = {True: ":green[Pass]", False: ":red[Fail]", None: ":gray[Not checkable]"}
            body = "\n".join(f"- {words[ok]}: {esc(name)}" for name, ok in checks)
            right.markdown("**Code checks**\n\n" + (body or "No limits to check."))
        st.caption(attribution(source) if source else no_source)

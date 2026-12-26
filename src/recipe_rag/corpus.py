"""Source adapters, cleaning and index build. Run: python -m recipe_rag.corpus build"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from . import config
from .nutrition import food_table
from .schema import Recipe
from .units import UNIT, parse_human_minutes, parse_ingredient, parse_iso_minutes, parse_servings

HF = "https://huggingface.co"
SOURCES = {
    "openrecipes": {"repo": "napsternxg/openrecipes-20170107-061401-recipeitems", "file": "20170107-061401-recipeitems.json.gz", "license": "CC BY 3.0"},
    "wikibooks": {"repo": "gossminn/wikibooks-cookbook", "file": "recipes_parsed.json", "license": "CC BY-SA 4.0"},
}

# Tasty Kitchen lost the place of any ingredient without an amount, so later names sit beside the wrong quantity
# ("3 Tablespoons Sea Salt" in a pie). The offset changes inside a recipe, so it cannot be repaired.
BROKEN_SOURCES = {"tastykitchen"}


def _clean(text: object) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(str(text or "")))).strip()


def from_openrecipes(rows: Iterator[dict]) -> Iterator[Recipe]:
    """Open Recipes stores no instructions by design: it links to the publisher for the method."""
    for r in rows:
        ingredients = [_clean(x) for x in str(r.get("ingredients") or "").split("\n")]
        # Section headings ("SAUCE:", "FOR THE CRUST") are mixed in with the ingredients.
        ingredients = [x for x in ingredients if x and not x.endswith(":") and not (x.isupper() and not re.search(r"\d", x))]
        prep, cook = parse_iso_minutes(r.get("prepTime")), parse_iso_minutes(r.get("cookTime"))
        total = parse_iso_minutes(r.get("totalTime")) or ((prep or 0) + (cook or 0) if cook else None)
        rid = r.get("_id")
        rid = rid.get("$oid") if isinstance(rid, dict) else rid
        rid = rid or hashlib.sha1(str(r.get("url")).encode()).hexdigest()[:24]
        yield Recipe(id=f"or:{rid}", title=_clean(r.get("name")), ingredients=ingredients,
                     instructions=_clean(r.get("description"))[:300], total_minutes=total,
                     servings=parse_servings(r.get("recipeYield")), source=str(r.get("source") or "openrecipes"),
                     url=str(r.get("url") or ""), license=SOURCES["openrecipes"]["license"])


def from_wikibooks(rows: Iterator[dict]) -> Iterator[Recipe]:
    """Rows of the parsed Wikibooks dump: recipe_data = {title, url, infobox, text_lines:[{line_type, section, text}]}."""
    for r in rows:
        d = r.get("recipe_data", r)
        box = {k.lower(): v for k, v in (d.get("infobox") or {}).items() if v}
        ing, steps = [], []
        for line in d.get("text_lines") or []:
            section, text = str(line.get("section") or "").lower(), _clean(line.get("text"))
            if not text:
                continue
            if "ingredient" in section and line.get("line_type") in ("ul", "ol", "li", "table", None):
                ing.append(text)
            elif re.search(r"procedure|preparation|method|direction|instruction", section):
                steps.append(text)
        title = _clean(d.get("title")).removeprefix("Cookbook:")
        yield Recipe(id="wb:" + re.sub(r"\W+", "-", title.lower()).strip("-"), title=title, ingredients=ing,
                     instructions=" ".join(steps)[:2000], total_minutes=parse_human_minutes(str(box.get("time") or "")),
                     servings=parse_servings(box.get("servings")), source="wikibooks",
                     url=str(d.get("url") or ""), license=SOURCES["wikibooks"]["license"])


def _nameless(line: str) -> bool:
    """Some publishers were scraped with the amount only ("4 4", "2 cups")."""
    words = parse_ingredient(line).name.split()
    return not words or all(w in UNIT or w in ("whole", "box", "drops") for w in words)


def usable(r: Recipe) -> bool:
    """Complete cases only: a recipe with no time or yield cannot be checked against a request."""
    return bool(r.source not in BROKEN_SOURCES and r.title and 3 <= len(r.ingredients) <= 30 and r.total_minutes and r.servings and r.url
                and sum(map(_nameless, r.ingredients)) <= 0.1 * len(r.ingredients))


def doc_text(r: Recipe) -> str:
    time = f"{r.total_minutes} minutes" if r.total_minutes else "time unknown"
    return f"{r.title}. {time}. Ingredients: {'; '.join(r.ingredients)}. {r.instructions[:300]}"


def assemble(recipes: Iterator[Recipe]) -> pd.DataFrame:
    table, seen, rows = food_table(), set(), []
    for r in recipes:
        if not usable(r):
            continue
        key = (re.sub(r"\W+", "", r.title.lower()), tuple(sorted(x.lower() for x in r.ingredients))[:3])
        if key in seen:
            continue
        seen.add(key)
        n = table.compute(r.ingredients, r.servings)
        # Per-serving values outside this range are parsing or yield errors, not food.
        # Recipes without a reference value cannot be scored on nutrition, so they stay out of the index.
        if n.kcal is None or not 20 <= n.kcal <= 2500 or n.protein_g > 150:
            continue
        r.kcal, r.protein_g = round(n.kcal, 1), round(n.protein_g, 1)
        r.nutrition_coverage = round(n.coverage, 3)
        rows.append(r.model_dump())
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True)


def read_rows(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        if path.name.removesuffix(".gz").endswith(".json"):
            first = f.read(1)
            f.seek(0)
            if first == "[":
                yield from json.load(f)
                return
        for line in f:
            if line.strip():
                yield json.loads(line)


def upstream_revisions() -> dict[str, str]:
    """Current commit of each upstream dataset. Cheap, so the scheduled job can call it every week."""
    out = {}
    with httpx.Client(timeout=30, follow_redirects=True) as c:
        for name, s in SOURCES.items():
            out[name] = c.get(f"{HF}/api/datasets/{s['repo']}").raise_for_status().json()["sha"]
    return out


def download(name: str, revision: str) -> Path:
    source = SOURCES[name]
    path = config.RAW / name / revision[:12] / source["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        url = f"{HF}/datasets/{source['repo']}/resolve/{revision}/{source['file']}"
        with httpx.stream("GET", url, timeout=120, follow_redirects=True) as resp, part.open("wb") as f:
            resp.raise_for_status()
            for chunk in resp.iter_bytes():
                f.write(chunk)
        part.rename(path)
    return path


def _embed(df: pd.DataFrame) -> np.ndarray:
    """Embed the table, reusing the vectors of recipes whose text and embedding model did not change."""
    from .retrieval import embed_documents

    texts = [doc_text(Recipe(**r)) for r in df.to_dict("records")]
    known: dict[str, np.ndarray] = {}
    if config.MANIFEST.exists() and json.loads(config.MANIFEST.read_text())["embed_model"] == config.EMBED_MODEL:
        old = pd.read_parquet(config.RECIPES).to_dict("records")
        known = {doc_text(Recipe(**r)): v for r, v in zip(old, np.load(config.EMBEDDINGS), strict=True)}
    new = [t for t in texts if t not in known]
    known.update(zip(new, embed_documents(new), strict=True) if new else ())
    return np.stack([known[t] for t in texts])


def build(paths: dict[str, Path], revisions: dict[str, str]) -> dict:
    def stream() -> Iterator[Recipe]:
        yield from from_wikibooks(read_rows(paths["wikibooks"]))
        yield from from_openrecipes(read_rows(paths["openrecipes"]))

    df = assemble(stream())
    vectors = _embed(df)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.RECIPES, compression="zstd", index=False)
    np.save(config.EMBEDDINGS, vectors)
    manifest = {
        "index_version": hashlib.sha256(config.RECIPES.read_bytes()).hexdigest()[:12],
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "revisions": revisions, "recipes": len(df),
        "by_license": df.license.value_counts().to_dict(),
        "embed_model": config.EMBED_MODEL,
    }
    config.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "refresh"])
    args = ap.parse_args()
    revisions = upstream_revisions()
    if args.command == "refresh" and config.MANIFEST.exists():
        if json.loads(config.MANIFEST.read_text())["revisions"] == revisions:
            print("sources unchanged; index left as it is")
            return
    paths = {n: download(n, r) for n, r in revisions.items()}
    print(json.dumps(build(paths, revisions), indent=2))


if __name__ == "__main__":
    main()

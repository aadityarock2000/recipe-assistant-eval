"""Exact dense search over the recipe index, metadata filters, and a cross-encoder reranker."""
from __future__ import annotations

from functools import cached_property, lru_cache

import numpy as np
import pandas as pd

from . import config
from .food_terms import SYNONYMS, diet_violations, has_ingredient, mentions_equipment, violations
from .nutrition import tokens
from .schema import Constraints, Recipe


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(config.RERANK_MODEL)


def embed_documents(texts: list[str]) -> np.ndarray:
    """Unit vectors stored as int8: a quarter of the size of float32, ranking almost unchanged."""
    out = np.zeros((len(texts), 384), dtype=np.int8)
    for i, v in enumerate(_embedder().embed([t[:1200] for t in texts], batch_size=64)):
        out[i] = np.round(v / np.linalg.norm(v) * 127).astype(np.int8)
    return out


def satisfies(r: Recipe, c: Constraints, ignore: frozenset[str] = frozenset()) -> bool:
    """Strict, code-defined relevance. Used for filtering and to label which questions are answerable."""
    if c.max_minutes and (r.total_minutes is None or r.total_minutes > c.max_minutes):
        return False
    if c.min_protein_g and "protein" not in ignore and (r.protein_g is None or r.protein_g < c.min_protein_g):
        return False
    if c.max_calories and "calories" not in ignore and (r.kcal is None or r.kcal > c.max_calories):
        return False
    if c.equipment and "equipment" not in ignore and not mentions_equipment(f"{r.title} {r.instructions}", c.equipment):
        return False
    if "have" not in ignore and not all(has_ingredient(r.ingredients, x) for x in c.have):
        return False
    return not (any(violations(r.ingredients, x) for x in c.exclude) or diet_violations(r.ingredients, c.diet))


class Index:
    def __init__(self, frame: pd.DataFrame, vectors: np.ndarray):
        if len(frame) != len(vectors):
            raise ValueError("recipes and embeddings are out of step; rebuild the index")
        self.frame, self.vectors = frame, vectors
        self.position = {rid: i for i, rid in enumerate(frame["id"])}

    @classmethod
    def load(cls) -> Index:
        return cls(pd.read_parquet(config.RECIPES), np.load(config.EMBEDDINGS, mmap_mode="r"))

    def __len__(self) -> int:
        return len(self.frame)

    def recipe(self, i: int) -> Recipe:
        row = self.frame.iloc[i].to_dict()
        clean = {k: (None if isinstance(v, float) and np.isnan(v) else list(v) if isinstance(v, np.ndarray) else v)
                 for k, v in row.items()}
        return Recipe(**clean)

    def all(self) -> list[Recipe]:
        rows = self.frame.astype(object).where(self.frame.notna(), None).to_dict("records")
        return [Recipe(**{**r, "ingredients": list(r["ingredients"])}) for r in rows]

    @cached_property
    def _recipes(self) -> list[Recipe]:
        return self.all()

    @cached_property
    def _text(self) -> list[str]:
        return ["\n".join(x).lower() for x in self.frame["ingredients"]]

    @lru_cache(maxsize=500)  # noqa: B019  one index lives for the whole process
    def _with_food(self, food: str) -> np.ndarray:
        """Rows using a food. A cheap substring test on word stems first, then the real rule."""
        names = [tokens(n)[-1] for n in [food, *SYNONYMS.get(" ".join(tokens(food)), [])]]
        stems = [n[:-1] if len(n) > 3 else n for n in names]
        return np.array([any(s in t for s in stems) and has_ingredient(r.ingredients, food)
                         for t, r in zip(self._text, self._recipes, strict=True)])

    def matching(self, c: Constraints) -> list[str]:
        """Ids of every recipe that strictly satisfies the constraints."""
        keep = np.ones(len(self), bool)
        for column, limit in (("total_minutes", c.max_minutes), ("kcal", c.max_calories)):
            if limit:
                keep &= self.frame[column].to_numpy(float) <= limit
        if c.min_protein_g:
            keep &= self.frame["protein_g"].to_numpy(float) >= c.min_protein_g
        for food in c.have:
            keep &= self._with_food(food)
        return [self._recipes[i].id for i in np.flatnonzero(keep) if satisfies(self._recipes[i], c)]

    def get(self, recipe_id: str) -> Recipe | None:
        # Models often copy "or:516c..." without the prefix. That still names exactly one recipe.
        i = next((self.position[x] for x in (recipe_id, f"or:{recipe_id}", f"wb:{recipe_id}") if x in self.position), None)
        return None if i is None else self.recipe(i)

    def similarity(self, query: str) -> np.ndarray:
        q = next(iter(_embedder().query_embed([query])))
        q = (q / np.linalg.norm(q)).astype(np.float32)
        out = np.empty(len(self), dtype=np.float32)
        for s in range(0, len(self), 16384):
            out[s:s + 16384] = self.vectors[s:s + 16384].astype(np.float32) @ q
        return out / 127

    def search(self, query: str, k: int, constraints: Constraints | None = None) -> list[Recipe]:
        """Top k by cosine. With constraints, walk down the ranking keeping recipes that satisfy them.

        If too few qualify, relax in a fixed order. Time, exclusions and diet are never relaxed.
        """
        order = np.argsort(-self.similarity(query))
        if constraints is None:
            return [self.recipe(int(i)) for i in order[:k]]
        hard = constraints.model_copy(update={"have": [], "min_protein_g": None, "max_calories": None, "equipment": None})
        pool = order[:3000]
        if constraints.max_minutes:
            pool = pool[self.frame["total_minutes"].to_numpy()[pool] <= constraints.max_minutes]
        candidates = [r for r in map(self.recipe, map(int, pool)) if satisfies(r, hard)]
        found: dict[str, Recipe] = {}
        for ignore in (frozenset(), frozenset({"equipment"}), frozenset({"equipment", "protein", "calories"}),
                       frozenset({"equipment", "protein", "calories", "have"})):
            for r in candidates:
                if r.id not in found and satisfies(r, constraints, ignore):
                    found[r.id] = r
                    if len(found) == k:
                        return list(found.values())
        return list(found.values())


def rerank(query: str, recipes: list[Recipe], k: int, constraints: Constraints | None = None) -> list[Recipe]:
    """Best k by cross-encoder. With constraints, recipes meeting all of them stay ahead of near misses."""
    if not recipes:
        return []
    from .corpus import doc_text

    scores = list(_reranker().rerank(query, [doc_text(r)[:1200] for r in recipes]))
    ranked = [recipes[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
    if constraints:
        ranked.sort(key=lambda r: not satisfies(r, constraints))
    return ranked[:k]


@lru_cache(maxsize=1)
def index() -> Index:
    return Index.load()

"""Human labels: draw the labeling sheet, load it back, and compare labelers.

    python -m recipe_rag.labels sample    # writes data/labels/items.jsonl once answers exist

Labels are CSV files in data/labels/, one per labeler: item_id,passed,note. An empty file means
"not labeled yet", and every number that depends on it is reported as pending, never filled in.
"""
from __future__ import annotations

import json
import random

import pandas as pd

from . import config
from .experiment import load_answers, load_questions
from .judge import show

DIR = config.DATA / "labels"
ITEMS = DIR / "items.jsonl"
SECOND_N = 50


def sample() -> list[dict]:
    """One answer per question, setups balanced, order shuffled, setup hidden from the labeler."""
    rng = random.Random(config.SEED)
    by_q: dict[str, list] = {}
    for r in load_answers():
        by_q.setdefault(r.qid, []).append(r)
    setups = sorted({(r.model, r.arm) for rs in by_q.values() for r in rs})
    qids = [q["qid"] for q in load_questions() if q["qid"] in by_q]
    rng.shuffle(qids)
    items = []
    for i, qid in enumerate(qids):
        model, arm = setups[i % len(setups)]
        rec = next(r for r in by_q[qid] if (r.model, r.arm) == (model, arm))
        items.append({"qid": qid, "arm": arm, "model": model,
                      "question": rec.question, "shown": show(rec)})
    rng.shuffle(items)  # number after shuffling, so an id says nothing about the setup
    items = [{"item_id": f"i{i:03d}", **it} for i, it in enumerate(items, 1)]
    for it in rng.sample(items, min(SECOND_N, len(items))):
        it["second"] = True
    return items


def load(labeler: str) -> pd.DataFrame:
    path = DIR / f"{labeler}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["item_id", "passed", "note"])
    df = pd.read_csv(path).drop_duplicates("item_id", keep="last").dropna(subset=["passed"])
    df["passed"] = df["passed"].astype(str).str.lower().isin(["1", "1.0", "true", "pass", "yes"])
    return df


def load_items() -> pd.DataFrame:
    return pd.read_json(ITEMS, lines=True) if ITEMS.exists() else pd.DataFrame(columns=["item_id", "qid", "arm", "model"])


if __name__ == "__main__":
    if (DIR / "main.csv").exists() and len(load("main")):
        raise SystemExit("data/labels/main.csv has labels; resampling would orphan them")
    DIR.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text("".join(json.dumps(x) + "\n" for x in sample()))

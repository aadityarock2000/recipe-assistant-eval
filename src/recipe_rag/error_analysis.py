"""Draw 100 answers for open coding, then count the coded failure types.

    python -m recipe_rag.error_analysis sample    # writes data/eval/error_analysis.csv with an empty note column

The sample is balanced across setups. Code-detected failures are filled in; the note is written by a reader who has
seen the whole answer. The coder column says who wrote it.
"""
from __future__ import annotations

import random

import pandas as pd

from . import config
from .checks import failure_types
from .experiment import load_answers

PATH = config.EVAL / "error_analysis.csv"
N = 100


def sample() -> pd.DataFrame:
    rng = random.Random(config.SEED + 1)
    scores = {(r["qid"], r["arm"], r["model"]): r for r in pd.read_parquet(config.SCORES).to_dict("records")}
    groups: dict[tuple, list] = {}
    for r in load_answers():
        groups.setdefault((r.model, r.arm), []).append(r)
    picks = [r for g in groups.values() for r in rng.sample(g, N // len(groups))]
    return pd.DataFrame([{
        "qid": r.qid, "arm": r.arm, "model": r.model, "passed_code_checks": bool(scores[(r.qid, r.arm, r.model)]["pass"]),
        "code_failures": ";".join(failure_types(scores[(r.qid, r.arm, r.model)])), "root_cause": "", "note": "", "coder": ""}
        for r in picks])


if __name__ == "__main__":
    if PATH.exists() and pd.read_csv(PATH)["note"].notna().any():
        raise SystemExit(f"{PATH} already has notes")
    sample().to_csv(PATH, index=False)

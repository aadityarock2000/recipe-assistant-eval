"""CI gates. Exit code 1 means a change made the assistant or its measurement worse.

    python -m recipe_rag.gate offline   # no key: re-score saved answers, check retrieval and published numbers
    python -m recipe_rag.gate live      # needs a key: fresh answers on 60 questions against the saved baseline
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config, stats
from .checks import score
from .experiment import load_questions, rescore
from .pipeline import answer
from .retrieval import index, satisfies
from .schema import Constraints

LIVE_N = 60
PRECISION_DROP = 0.03


def filtered_precision() -> float:
    """Share of the app's top 5 that strictly satisfy the request, on answerable questions."""
    vals = []
    for q in load_questions():
        if q["n_feasible"]:
            c = Constraints(**q["gold"])
            hits = index().search(q["question"], 5, c)
            vals.append(np.mean([satisfies(r, c) for r in hits]) if hits else 0.0)
    return float(np.mean(vals))


def offline() -> list[str]:
    """Code changes must not move published numbers silently: a change here needs a regenerated summary."""
    problems = []
    published = json.loads((config.RESULTS / "summary.json").read_text())
    df = rescore(out=config.CACHE / "scores.parquet")
    for s in published["setups"]:
        now = df[(df.arm == s["arm"]) & (df.model == s["model"])]["pass"].mean()
        if abs(now - s["pass"]["rate"]) > 1e-9:
            problems.append(f"{s['key']}: published pass rate {s['pass']['rate']:.3f}, recomputed {now:.3f}. Run recipe_rag.report.")
    base_path = config.RESULTS / "retrieval_baseline.json"
    now = filtered_precision()
    if base_path.exists():
        base = json.loads(base_path.read_text())["filtered_precision_at_5"]
        print(f"filtered precision@5: {now:.3f} (baseline {base:.3f})")
        if now < base - PRECISION_DROP:
            problems.append(f"retrieval precision fell from {base:.3f} to {now:.3f}")
    else:
        base_path.write_text(json.dumps({"filtered_precision_at_5": now}) + "\n")
    return problems


def live() -> list[str]:
    """Paired test against saved answers to the same questions. Fails only on a significant drop."""
    saved = pd.read_parquet(config.SCORES)
    model = config.GEN_MODEL or saved.model.iloc[0]
    saved = saved[(saved.arm == "rag_full") & (saved.model == model)].set_index("qid")["pass"]
    questions = [q for q in load_questions() if q["qid"] in saved.index][:LIVE_N]
    new = [score(answer(q["question"], "rag_full", model, qid=q["qid"], use_cache=False), Constraints(**q["gold"]),
                 index().get)["pass"] for q in questions]
    r = stats.paired_binary(new, [bool(saved[q["qid"]]) for q in questions])
    print(f"live: {np.mean(new):.0%} now, {r.diff * 100:+.0f} pts vs baseline (95% CI {r.lo * 100:+.0f} to {r.hi * 100:+.0f}), p={r.p_value:.3f}")
    return ["live pass rate dropped significantly"] if r.diff < 0 and r.p_value < 0.05 else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["offline", "live"])
    mode = ap.parse_args().mode
    config.CACHE.mkdir(exist_ok=True)
    if not (config.RESULTS / "summary.json").exists():
        print("No saved results yet, so there is nothing to compare with. Run the experiment first.")
        return
    problems = offline() if mode == "offline" else live()
    for p in problems:
        print("FAIL:", p)
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()

"""Run every arm on the same questions, score, judge and log to MLflow.

    python -m recipe_rag.experiment run --models A,B    # generate and score
    python -m recipe_rag.experiment judge               # LLM judge over the same answers
    python -m recipe_rag.experiment merge               # join shards written by the CI matrix
    python -m recipe_rag.experiment score               # re-score saved answers (free, no key needed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import config
from .checks import score
from .judge import judge, show
from .llm import LLMUnavailable
from .pipeline import answer
from .retrieval import index
from .schema import ARMS, Constraints, RunRecord


def load_questions(path: Path = config.QUESTIONS) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_answers(path: Path = config.ANSWERS) -> list[RunRecord]:
    return [RunRecord.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


def in_shard(items: list, shard: str) -> list:
    i, n = map(int, shard.split("/"))
    return items[i::n]


def run(models: list[str], arms: tuple[str, ...], limit: int | None, workers: int, out: Path, shard: str = "0/1") -> None:
    version = json.loads(config.MANIFEST.read_text())["index_version"]
    questions = in_shard(load_questions()[:limit], shard)
    done = {(r.qid, r.arm, r.model): r for r in (load_answers(out) if out.exists() else [])
            if r.answer is not None and r.index_version == version}
    # Question by question, so all arms of a pair run on the same machine minutes apart.
    jobs = [(q, a, m) for m in models for q in questions for a in arms if (q["qid"], a, m) not in done]
    print(f"{len(jobs)} to run, {len(done)} already done")

    stopped = threading.Event()

    def one(job) -> RunRecord | None:
        q, a, m = job
        if stopped.is_set():
            return None
        try:
            rec = answer(q["question"], a, m, qid=q["qid"])
        except LLMUnavailable as e:  # quota used up or key refused: not an answer, so nothing is recorded
            if not stopped.is_set():
                print(f"stopping, run again to resume: {e}", flush=True)
            stopped.set()
            return None
        except Exception as e:  # recorded as a failed answer: dropping it would bias the pairs
            rec = RunRecord(qid=q["qid"], question=q["question"], arm=a, model=m, answer=None, error=f"{type(e).__name__}: {e}"[:300])
        rec.index_version = version
        return rec

    order = {q["qid"]: i for i, q in enumerate(load_questions())}

    def save() -> None:
        rows = sorted(done.values(), key=lambda r: (r.model, ARMS.index(r.arm), order.get(r.qid, 0)))
        out.write_text("".join(r.model_dump_json() + "\n" for r in rows))

    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, rec in enumerate(pool.map(one, jobs), 1):
            if rec is None:
                continue
            done[(rec.qid, rec.arm, rec.model)] = rec
            if i % 10 == 0:
                save()
                print(f"{i}/{len(jobs)}", flush=True)
    save()


def rescore(answers: Path = config.ANSWERS, out: Path = config.SCORES) -> pd.DataFrame:
    gold = {q["qid"]: q for q in load_questions()}
    rows = []
    for rec in load_answers(answers):
        if rec.qid not in gold:
            continue
        row = score(rec, Constraints(**gold[rec.qid]["gold"]), index().get)
        row["feasible"] = gold[rec.qid]["n_feasible"] > 0
        rows.append(row)
    df = pd.DataFrame(rows)
    judged = config.RESULTS / "judge.jsonl"
    if judged.exists():
        j = pd.read_json(judged, lines=True)
        df = df.merge(j[["qid", "arm", "model", "judge_pass"]], on=["qid", "arm", "model"], how="left")
    df.to_parquet(out, index=False)
    return df


def answer_sha(rec: RunRecord) -> str:
    """Ties a verdict to the exact text judged, so a regenerated answer is judged again."""
    return hashlib.sha256(show(rec).encode()).hexdigest()[:12]


def run_judge(model: str, workers: int, out: Path, shard: str = "0/1") -> None:
    saved = config.RESULTS / "judge.jsonl"
    done = {(j["qid"], j["arm"], j["model"], j["answer_sha"]) for j in map(json.loads, saved.read_text().splitlines())
            if j["judge_model"] == model and j["judge_pass"] is not None} if saved.exists() else set()
    recs = in_shard([r for r in load_answers() if (r.qid, r.arm, r.model, answer_sha(r)) not in done], shard)

    def one(rec: RunRecord) -> dict:
        v, usd = judge(rec, model)
        return {"qid": rec.qid, "arm": rec.arm, "model": rec.model, "judge_model": model, "answer_sha": answer_sha(rec), "cost_usd": usd,
                "judge_pass": v.passed if v else None, "critique": v.critique if v else "unparseable"}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, recs))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def merge(shards: Path) -> None:
    """Join shard files with what is already saved, keeping one row per question, arm and model, in test-set order."""
    order = {q["qid"]: i for i, q in enumerate(load_questions())}
    for name in ("answers", "judge"):
        rows = {}
        for p in [config.RESULTS / f"{name}.jsonl", *sorted(shards.glob(f"{name}-*.jsonl"))]:
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                r = json.loads(line)
                rows[(r["model"], ARMS.index(r["arm"]), order[r["qid"]])] = line
        if rows:
            (config.RESULTS / f"{name}.jsonl").write_text("".join(rows[k] + "\n" for k in sorted(rows)))
            print(f"{name}: {len(rows)} rows")


def log_mlflow(df: pd.DataFrame) -> None:
    """One MLflow run per arm and model, with per-question assessments through mlflow.genai.evaluate."""
    # SQLite takes one writer at a time. More workers exhaust the connection pool and lose traces.
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    os.environ.setdefault("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    import mlflow
    from mlflow.genai.scorers import scorer

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{config.ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("recipe-rag")
    gold = {q["qid"]: q for q in load_questions()}
    answers = {(r.qid, r.arm, r.model): r for r in load_answers()}
    checks = ["pass", "time", "have", "exclude", "diet", "targets", "grounded", "kcal_ok", "protein_ok"]

    def make(name: str):
        @scorer(name=name)
        def fn(outputs):
            v = outputs["checks"].get(name)
            return None if v is None else bool(v)
        return fn

    for (model, arm), g in df.groupby(["model", "arm"], sort=False):
        data = []
        for row in g.to_dict("records"):
            rec = answers[(row["qid"], arm, model)]
            data.append({
                "inputs": {"question": rec.question},
                "outputs": {"answer": rec.answer.model_dump() if rec.answer else None,
                            "checks": {k: None if pd.isna(row[k]) else bool(row[k]) for k in checks}},
                "expectations": {"constraints": gold[row["qid"]]["gold"]}})
        with mlflow.start_run(run_name=f"{arm} | {model}"):
            mlflow.log_params({"arm": arm, "model": model, "n": len(g)})
            mlflow.genai.evaluate(data=data, scorers=[make(c) for c in checks])
            mlflow.log_metrics({"pass_rate": float(g["pass"].mean()), "mean_cost_usd": float(g.cost_usd.mean()),
                                "p50_latency_s": float(g.latency_s.median())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "judge", "merge", "score", "mlflow"])
    ap.add_argument("--models", default=config.GEN_MODEL, help="comma-separated generator models")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--judge-model", default=config.JUDGE_MODEL)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", default="0/1", help="i/n: this machine's share of the questions")
    ap.add_argument("--out", type=Path, help="write a shard here and skip scoring")
    a = ap.parse_args()
    if a.command == "run":
        run([m for m in a.models.split(",") if m], tuple(a.arms.split(",")), a.limit, a.workers, a.out or config.ANSWERS, a.shard)
    elif a.command == "judge":
        run_judge(a.judge_model, a.workers, a.out or config.RESULTS / "judge.jsonl", a.shard)
    elif a.command == "merge":
        merge(config.RESULTS / "shards")
    elif a.command == "score":
        df = rescore()
        print(df.groupby(["model", "arm"], sort=False)["pass"].agg(["mean", "size"]))
    else:
        log_mlflow(rescore())
    if a.command in ("run", "judge", "merge") and not a.out:
        rescore()


if __name__ == "__main__":
    main()

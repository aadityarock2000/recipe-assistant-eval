"""Turn scores into results/summary.json: the only file the README, the app and CI read numbers from."""
from __future__ import annotations

import json
import re
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import config, labels, stats
from .checks import FAILURE_TYPES, failure_types
from .experiment import load_answers, load_questions, rescore
from .retrieval import index
from .schema import ARM_LABELS, ARMS, Constraints

# Fixed before the results were seen. rag_full was designed before the run but is not one of the three planned questions, so it is exploratory.
PRIMARY_CONTRASTS = [("rag", "plain"), ("rag_usda", "rag"), ("rag_rerank", "rag")]
EXPLORATORY = [("rag_full", "rag"), ("rag_full", "plain")]
CHECKS = ["valid", "time", "have", "exclude", "diet", "targets", "grounded", "kcal_ok", "protein_ok"]


def _rate(s: pd.Series) -> dict:
    s = s.dropna().astype(bool)
    rate, lo, hi = stats.wilson(int(s.sum()), len(s))
    return {"rate": rate, "lo": lo, "hi": hi, "n": len(s)}


def _boot(s: pd.Series, stat=np.median) -> dict:
    v, lo, hi = stats.bootstrap_mean(s.to_numpy(float), stat=stat)
    return {"value": v, "lo": lo, "hi": hi, "n": int(s.notna().sum())}


def retrieval_metrics() -> dict:
    """RAGAS, for retrieval only: ID-based context precision and recall, with code-defined relevance."""
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    relevant = {q["qid"]: index().matching(Constraints(**q["gold"])) for q in load_questions()}
    precision, recall = IDBasedContextPrecision(), IDBasedContextRecall()
    out: dict = {}
    model = load_answers()[0].model  # retrieval does not depend on the generator
    for arm in ARMS[1:]:
        p, r = [], []
        for rec in load_answers():
            ref = relevant.get(rec.qid)
            if rec.arm != arm or rec.model != model or not ref or not rec.retrieved_ids:
                continue
            s = SingleTurnSample(retrieved_context_ids=rec.retrieved_ids, reference_context_ids=ref)
            p.append(precision.single_turn_score(s))
            if len(ref) <= 5:  # with k = 5, recall is capped below 1 when more than 5 recipes qualify
                r.append(recall.single_turn_score(s))
        out[arm] = {"precision_at_5": _boot(pd.Series(p, dtype=float), np.mean), "recall_at_5": _boot(pd.Series(r, dtype=float), np.mean)}
    return out


def judge_block(df: pd.DataFrame) -> dict:
    main, second, items = labels.load("main"), labels.load("second"), labels.load_items()
    out: dict = {"n_items": len(items), "n_main": len(main), "n_second": len(second), "quality": None, "human_kappa": None}
    both = main.merge(second, on="item_id")
    if len(both) >= 20:
        k, lo, hi = stats.kappa_ci(both.passed_x, both.passed_y)
        out["human_kappa"] = {"kappa": k, "lo": lo, "hi": hi, "n": len(both)}
    if "judge_pass" in df and len(main):
        cal = main.merge(items, on="item_id").merge(df[["qid", "arm", "model", "judge_pass"]], on=["qid", "arm", "model"]).dropna(subset=["judge_pass"])
        if cal.passed.sum() >= 10 and (~cal.passed).sum() >= 10:
            out["quality"] = asdict(stats.judge_quality(cal.passed, cal.judge_pass.astype(bool)))
            out["_cal"] = cal
    return out


def build() -> dict:
    df = pd.read_parquet(config.SCORES)
    jb = judge_block(df)
    cal = jb.pop("_cal", None)
    retrieval = retrieval_metrics()
    setups, outcomes, costs, failures, contrasts = [], {}, {}, {}, []
    order = [q["qid"] for q in load_questions()]
    for model in df.model.unique():
        for arm in ARMS:
            g = df[(df.model == model) & (df.arm == arm)].set_index("qid").reindex(order).dropna(subset=["arm"])
            if g.empty:
                continue
            if len(g) != len(order):
                raise SystemExit(f"{arm} on {model} covers {len(g)} of {len(order)} questions; pairs would be broken. Finish the run.")
            key = f"{arm}|{model}"
            rows = g.reset_index().to_dict("records")
            types = [failure_types(r) for r in rows]
            failures[key] = {t: sum(t in x for x in types) for t in FAILURE_TYPES}
            outcomes[key], costs[key] = g["pass"].to_numpy(bool), float(g.cost_usd.mean())
            j = None
            if "judge_pass" in g and g.judge_pass.notna().any():
                j = {"raw": _rate(g.judge_pass), "corrected": None}
                if cal is not None:
                    v, lo, hi = stats.corrected_pass_rate(g.judge_pass.dropna().astype(bool), cal.passed, cal.judge_pass.astype(bool))
                    j["corrected"] = {"rate": v, "lo": lo, "hi": hi}
            setups.append({
                "key": key, "arm": arm, "model": model, "label": ARM_LABELS[arm], "n": len(g), "pass": _rate(g["pass"]),
                "pass_feasible": _rate(g.loc[g.feasible.astype(bool), "pass"]),
                "pass_first": _rate(g["pass_first"]), "pass_no_time": _rate(g["pass_no_time"]), "mean_options": float(g.n_options.mean()),
                "checks": {c: _rate(g[c]) for c in CHECKS},
                "kcal_ape": _boot(g.kcal_ape), "protein_ape": _boot(g.protein_ape), "protein_abs_err_g": _boot(g.protein_abs_err),
                "kcal_abs_err": _boot(g.kcal_abs_err), "cost_per_1k_usd": costs[key] * 1000,
                "latency_p50_s": float(g.latency_s.median()), "latency_p95_s": float(g.latency_s.quantile(0.95)),
                "judge": j, "retrieval": retrieval.get(arm)})
        block = []
        for primary, pairs in ((True, PRIMARY_CONTRASTS), (False, EXPLORATORY)):
            rows = [(a, b, stats.paired_binary(outcomes[f"{a}|{model}"], outcomes[f"{b}|{model}"]))
                    for a, b in pairs if f"{a}|{model}" in outcomes and f"{b}|{model}" in outcomes]
            for (a, b, r), p in zip(rows, stats.holm([r.p_value for *_, r in rows]), strict=True):
                block.append({"model": model, "a": a, "b": b, "primary": primary, "p_holm": p, **asdict(r)})
        contrasts += block
    summary = {
        "index": json.loads(config.MANIFEST.read_text()), "prices": json.loads((config.ROOT / "prices.json").read_text()),
        "n_questions": len(order), "setups": setups, "contrasts": contrasts,
        "frontier": stats.cheapest_tied(costs, outcomes), "failure_types": FAILURE_TYPES, "failures": failures, "human_labels": jb}
    summary = json.loads(json.dumps(summary, default=float).replace("NaN", "null"))
    (config.RESULTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def pct(d: dict | None) -> str:
    return "n/a" if not d or d["rate"] is None else f"{d['rate']:.0%} ({d['lo']:.0%} to {d['hi']:.0%})"


def tables(s: dict) -> str:
    """The generated part of the README."""
    out = ["| Setup | Model | All constraints met (95% CI) | Judge pass, corrected | Protein error, median | Calorie error, median | Copied facts intact | USD per 1,000 | p50 latency |",
           "|---|---|---|---|---|---|---|---|---|"]
    pick = s["frontier"]["pick"]

    def ape(d):
        return "n/a" if d["value"] is None else f"{d['value']:.0%}"

    for x in s["setups"]:
        j = "pending labels" if not x["judge"] or not x["judge"]["corrected"] else pct(x["judge"]["corrected"])
        name = f"**{x['label']}** (pick)" if x["key"] == pick else x["label"]
        out.append(f"| {name} | {x['model']} | {pct(x['pass'])} | {j} | {ape(x['protein_ape'])} | {ape(x['kcal_ape'])} | "
                   f"{pct(x['checks']['grounded']) if x['arm'] != 'plain' else 'no source'} | {x['cost_per_1k_usd']:.2f} | {x['latency_p50_s']:.1f} s |")
    out += ["", "| Comparison | Model | Difference (95% CI) | Only first passes / only second | McNemar p, Holm | Status |", "|---|---|---|---|---|---|"]
    for c in s["contrasts"]:
        p = "<0.001" if c["p_holm"] < 0.001 else f"{c['p_holm']:.3f}"
        out.append(f"| {ARM_LABELS[c['a']]} vs {ARM_LABELS[c['b']]} | {c['model']} | {c['diff'] * 100:+.0f} pts ({c['lo'] * 100:+.0f} to {c['hi'] * 100:+.0f}) | "
                   f"{c['a_only']} / {c['b_only']} | {p} | {'primary' if c['primary'] else 'exploratory'} |")
    out[:0] = ["Protein and calorie errors compare what the answer states with a USDA calculation. The USDA setups are shown that calculation, "
               "so their near-zero error means they copy it correctly.", ""]
    out += ["", "Does the ranking depend on how strict the pass rule is? Retrieval precision is the share of the 5 supplied recipes that meet every limit, "
            "on answerable questions (RAGAS, ID-based).", "",
            "| Setup | Model | Main rule | First option only | Time limit ignored | Retrieval precision |", "|---|---|---|---|---|---|"]
    for x in s["setups"]:
        prec = f"{x['retrieval']['precision_at_5']['value']:.0%}" if x["retrieval"] else "none"
        out.append(f"| {x['label']} | {x['model']} | {x['pass']['rate']:.0%} | {x['pass_first']['rate']:.0%} | {x['pass_no_time']['rate']:.0%} | {prec} |")
    model = s["setups"][0]["model"]
    cols = [x for x in s["setups"] if x["model"] == model]
    out += ["", f"Failure types, answers affected out of {s['n_questions']} ({model}). One answer can have several.", "",
            "| Failure type | " + " | ".join(x["label"] for x in cols) + " |", "|---|" + "---|" * len(cols)]
    for t, name in s["failure_types"].items():
        out.append(f"| {name} | " + " | ".join("n/a" if t == "ungrounded" and x["arm"] == "plain" else str(s["failures"][x["key"]][t]) for x in cols) + " |")
    return "\n".join(out)


def main() -> None:
    rescore()  # never report scores older than the checks
    text = tables(build())
    readme = config.ROOT / "README.md"
    body = readme.read_text()
    if "<!-- results:start -->" in body:
        readme.write_text(re.sub(r"(<!-- results:start -->\n).*(\n<!-- results:end -->)", lambda m: m[1] + text + m[2], body, flags=re.S))
    print(text)


if __name__ == "__main__":
    main()

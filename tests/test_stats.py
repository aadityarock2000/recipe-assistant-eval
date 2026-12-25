import numpy as np
import pytest

from recipe_rag import stats


def test_mcnemar_uses_only_discordant_pairs():
    a = np.array([1] * 50 + [1] * 10 + [0] * 2 + [0] * 38, bool)
    b = np.array([1] * 50 + [0] * 10 + [1] * 2 + [0] * 38, bool)
    r = stats.paired_binary(a, b)
    assert (r.a_only, r.b_only) == (10, 2)
    assert r.diff == pytest.approx(0.08)
    assert r.p_value == pytest.approx(0.03857, abs=1e-4)  # 2 * P(Bin(12, .5) <= 2)
    assert r.lo < r.diff < r.hi


def test_identical_arms_have_p_one():
    x = np.array([True, False] * 10)
    assert stats.paired_binary(x, x).p_value == 1.0


def test_power_matches_simulation():
    n, diff, disc = 240, 0.10, 0.25
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(1500):
        u = rng.random(n)
        p10, p01 = (disc + diff) / 2, (disc - diff) / 2
        a = np.where(u < p10, 1, 0)
        b = np.where((u >= p10) & (u < p10 + p01), 1, 0)
        hits += stats.paired_binary(a, b).p_value < 0.05
    assert stats.mcnemar_power(n, diff, disc) == pytest.approx(hits / 1500, abs=0.035)


def test_required_n_is_minimal():
    n = stats.required_n(0.10, 0.25)
    assert stats.mcnemar_power(n, 0.10, 0.25) >= 0.8


def test_kappa_known_value():
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert stats.cohen_kappa(a, b) == pytest.approx(0.4)


def test_correction_recovers_true_rate_and_covers():
    rng = np.random.default_rng(1)
    covered = 0
    for s in range(100):
        truth = rng.random(1000) < 0.6
        judge = np.where(truth, rng.random(1000) < 0.9, rng.random(1000) < 0.25)
        est, lo, hi = stats.corrected_pass_rate(judge[200:], truth[:200], judge[:200], n_boot=1000, seed=s)
        covered += lo <= 0.6 <= hi
        assert abs(judge[200:].mean() - 0.6) > 0.02 or abs(est - 0.6) < 0.2
    assert covered >= 88


def test_chance_level_judge_is_refused():
    h = np.array([1, 0] * 20, bool)
    assert np.isnan(stats.corrected_pass_rate(h, h, ~h)[0])


def test_cheapest_tied_prefers_cheap_when_not_separable():
    base = np.array([1] * 160 + [0] * 80, bool)
    near = base.copy()
    near[:3] = False
    bad = base.copy()
    bad[:60] = False
    r = stats.cheapest_tied({"best": 3.0, "near": 1.0, "bad": 0.1}, {"best": base, "near": near, "bad": bad})
    assert r["pick"] == "near" and "bad" not in r["tied"]

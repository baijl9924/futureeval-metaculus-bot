from __future__ import annotations

from futureeval.backtest import DEFAULT_SNAPSHOT_PATH, load_resolved_snapshot, run_benchmark


def test_snapshot_integrity() -> None:
    snap = load_resolved_snapshot(DEFAULT_SNAPSHOT_PATH)
    assert snap["license"] == "CC-BY-SA-4.0"
    assert snap["question_count"] >= 30
    assert snap["by_source"]["metaculus"] >= 1
    for q in snap["questions"]:
        assert q["resolved_to"] in (0.0, 1.0)
        assert len(q["forecasts"]) >= 5


def test_benchmark_beats_naive_prior() -> None:
    report = run_benchmark(DEFAULT_SNAPSHOT_PATH, n_folds=5, trim_frac=0.1)
    naive = report["metrics"]["naive_prior_50pct"]
    pooled = report["metrics"]["trimmed_logit_d1"]
    oof = report["metrics"]["trimmed_logit_oof_extremized"]
    assert pooled["brier"] < naive["brier"]
    assert pooled["log_score"] > naive["log_score"]
    assert oof["brier"] < naive["brier"]
    assert len(report["oof_selected_d_per_fold"]) == 5

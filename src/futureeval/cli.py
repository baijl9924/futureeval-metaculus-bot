"""Command-line interface for scanning, backtesting, and running futureeval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from futureeval.backtest import DEFAULT_SNAPSHOT_PATH, run_benchmark
from futureeval.forecaster import (
    EnsembleForecaster,
    OfflineBaselineForecaster,
    build_llm_clients_from_env,
)
from futureeval.metaculus_client import (
    MetaculusClient,
    TournamentNotOpenError,
    extract_open_questions,
)
from futureeval.research import build_evidence_dossier


def _summarize_post(post: dict[str, Any]) -> dict[str, Any]:
    q = post.get("question") or {}
    grp = post.get("group_of_questions") or {}
    if post.get("notebook"):
        kind = "notebook"
    elif grp:
        kind = "group_of_questions"
    else:
        kind = str(q.get("type") or "unknown")
    sc = q.get("scaling") or {}
    return {
        "post_id": post.get("id"),
        "question_id": q.get("id"),
        "title": post.get("title"),
        "status": post.get("status"),
        "type": kind,
        "nr_forecasters": post.get("nr_forecasters"),
        "open_time": post.get("open_time"),
        "scheduled_close_time": post.get("scheduled_close_time"),
        "open_lower_bound": q.get("open_lower_bound"),
        "open_upper_bound": q.get("open_upper_bound"),
        "inbound_outcome_count": q.get("inbound_outcome_count"),
        "zero_point": sc.get("zero_point"),
        "range_min": sc.get("range_min"),
        "range_max": sc.get("range_max"),
        "options_count": len(q.get("options") or []),
    }


def _cmd_scan(args: argparse.Namespace) -> int:
    client = MetaculusClient(min_interval_seconds=args.min_interval)
    try:
        proj = client.get_tournament(args.tournament)
    except TournamentNotOpenError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    open_posts = client.fetch_posts(args.tournament, statuses="open", limit=100)
    open_qs = extract_open_questions(open_posts, tournament_slug=str(proj.get("slug") or proj.get("id")))
    type_counts: dict[str, int] = {}
    for q in open_qs:
        type_counts[q.qtype] = type_counts.get(q.qtype, 0) + 1

    recent_posts: list[dict[str, Any]] = []
    if args.include_recent > 0:
        recent_posts = client.fetch_posts(
            args.tournament, order_by="-open_time", limit=min(args.include_recent, 100), max_pages=1
        )[: args.include_recent]

    report = {
        "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tournament_query": args.tournament,
        "project": {
            "id": proj.get("id"),
            "slug": proj.get("slug"),
            "name": proj.get("name"),
            "type": proj.get("type"),
            "prize_pool": proj.get("prize_pool"),
            "is_ongoing": proj.get("is_ongoing"),
            "start_date": proj.get("start_date"),
            "close_date": proj.get("close_date"),
            "forecasters_count": proj.get("forecasters_count"),
        },
        "open_posts_count": len(open_posts),
        "open_forecastable_questions_count": len(open_qs),
        "open_question_types": type_counts,
        "open_posts": [_summarize_post(p) for p in open_posts],
        "recent_posts": [_summarize_post(p) for p in recent_posts],
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")
    print(
        f"[{report['project']['name']} (id={report['project']['id']}, "
        f"forecasters={report['project']['forecasters_count']}, "
        f"prize={report['project']['prize_pool']})] "
        f"open_posts={len(open_posts)} forecastable={len(open_qs)} types={type_counts}"
    )
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    report = run_benchmark(args.data, n_folds=args.folds, trim_frac=args.trim_frac)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")
    print(
        f"Backtest n={report['question_count']} (positive_rate={report['positive_rate']}, "
        f"recommended_d={report['recommended_extremize_d']}):"
    )
    for name, vals in report["metrics"].items():
        if "ece_10" in vals:
            print(
                f"  {name}: Brier={vals['brier']:.5f} Log={vals['log_score']:.5f} "
                f"ECE={vals['ece_10']:.5f} PeerDelta={vals['peer_log_delta_vs_median']:+.5f}"
            )
        else:
            print(
                f"  {name}: Brier={vals['brier']:.5f} Log={vals['log_score']:.5f} "
                f"LogClamped={vals['log_score_clamped_005_995']:.5f}"
            )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.live and not args.dry_run:
        if not os.environ.get("METACULUS_TOKEN", "").strip():
            print("ERROR: --live requires METACULUS_TOKEN in the environment.", file=sys.stderr)
            return 2
        clients = build_llm_clients_from_env()
        if not clients:
            print(
                "ERROR: --live requires an LLM API key (OPENAI_API_KEY / LLM_API_KEY / ANTHROPIC_API_KEY). "
                "Refusing to submit uninformative offline baselines.",
                file=sys.stderr,
            )
            return 2
        forecaster: Any = EnsembleForecaster(
            clients, trim_frac=args.trim_frac, extremize_d=args.extremize_d
        )
        live_mode = True
    else:
        clients = build_llm_clients_from_env()
        if clients and not args.force_baseline:
            forecaster = EnsembleForecaster(
                clients, trim_frac=args.trim_frac, extremize_d=args.extremize_d
            )
        else:
            forecaster = OfflineBaselineForecaster()
        live_mode = False

    client = MetaculusClient(min_interval_seconds=args.min_interval)
    try:
        questions = client.fetch_open_questions(args.tournament)
    except TournamentNotOpenError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.max_questions > 0:
        questions = questions[: args.max_questions]

    results: list[dict[str, Any]] = []
    for q in questions:
        dossier = build_evidence_dossier(
            q, enabled=not args.no_research, token_budget=args.token_budget
        )
        res = forecaster.forecast(q, dossier)
        submission: dict[str, Any] = {"status": "dry_run"}
        if live_mode:
            submission = client.submit_forecast_with_comment(
                q,
                res.payload,
                res.comment,
                is_private=not args.public_comments,
                skip_existing=not args.force,
            )
        results.append(
            {
                "post_id": res.post_id,
                "question_id": res.question_id,
                "title": res.question_title,
                "type": res.qtype,
                "mode": res.mode,
                "summary": res.summary,
                "payload": res.payload,
                "comment": res.comment,
                "submission": submission,
            }
        )

    out_obj = {
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tournament": args.tournament,
        "live": live_mode,
        "question_count": len(results),
        "results": results,
    }
    text = json.dumps(out_obj, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")
    print(f"Completed tournament={args.tournament} live={live_mode} questions={len(results)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="futureeval",
        description="Multi-domain research-grounded AI forecasting bot for Metaculus.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Inspect tournament metadata and open questions live.")
    p_scan.add_argument("--tournament", required=True, help="minibench | 33016 | spring-2027 | <slug>")
    p_scan.add_argument("--include-recent", type=int, default=0, help="Include N most recent posts.")
    p_scan.add_argument("--min-interval", type=float, default=1.5, help="Seconds between API requests.")
    p_scan.add_argument("--out", default="", help="Write JSON report to this path.")
    p_scan.set_defaults(func=_cmd_scan)

    p_bt = sub.add_parser("backtest", help="Run reproducible calibration benchmark on resolved snapshot.")
    p_bt.add_argument("--data", default=str(DEFAULT_SNAPSHOT_PATH), help="Path to resolved JSON snapshot.")
    p_bt.add_argument("--folds", type=int, default=5, help="Number of CV folds for OOF d tuning.")
    p_bt.add_argument("--trim-frac", type=float, default=0.1, help="Symmetric trim fraction for logit pool.")
    p_bt.add_argument("--out", default="", help="Write JSON report to this path.")
    p_bt.set_defaults(func=_cmd_backtest)

    p_run = sub.add_parser("run", help="Forecast open questions (dry-run by default).")
    p_run.add_argument("--tournament", required=True, help="minibench | 33016 | spring-2027 | <slug>")
    mode_grp = p_run.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", default=False, help="Do not submit live.")
    mode_grp.add_argument("--live", action="store_true", default=False, help="Submit live forecasts + comments.")
    p_run.add_argument("--force-baseline", action="store_true", help="Force offline baseline in dry-run.")
    p_run.add_argument("--no-research", action="store_true", help="Disable live web research adapters.")
    p_run.add_argument("--force", action="store_true", help="Re-submit even if an active forecast already exists.")
    p_run.add_argument("--public-comments", action="store_true", help="Post public instead of private comments.")
    p_run.add_argument("--max-questions", type=int, default=0, help="Limit number of questions (0 = all).")
    p_run.add_argument("--token-budget", type=int, default=1600, help="Evidence snippet token budget.")
    p_run.add_argument("--trim-frac", type=float, default=0.1, help="Symmetric logit-pool trim fraction.")
    p_run.add_argument("--extremize-d", type=float, default=1.0, help="Neyman extremization factor.")
    p_run.add_argument("--min-interval", type=float, default=1.5, help="Seconds between API requests.")
    p_run.add_argument("--out", default="", help="Write JSON run output to this path.")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

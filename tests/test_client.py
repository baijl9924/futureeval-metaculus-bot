from __future__ import annotations

import pytest

from futureeval.metaculus_client import (
    MIN_COMMENT_LENGTH,
    MetaculusClient,
    OpenQuestion,
    TournamentNotOpenError,
    build_forecast_payload,
    extract_open_questions,
    has_active_forecast,
    resolve_tournament_identifier,
)


def _sample_question(qtype: str = "binary", my_forecasts: dict | None = None) -> OpenQuestion:
    raw = {"id": 101, "type": qtype, "status": "open"}
    if my_forecasts is not None:
        raw["my_forecasts"] = my_forecasts
    return OpenQuestion(
        post_id=202,
        question_id=101,
        post_title="Test question",
        question_title="Test question",
        label="",
        qtype=qtype,
        status="open",
        unit="",
        open_time=None,
        close_time=None,
        resolve_time=None,
        resolution_criteria="Resolves Yes if event occurs.",
        fine_print="",
        description="",
        options=("Yes", "No") if qtype == "multiple_choice" else (),
        raw_question=raw,
    )


def test_resolve_tournament_aliases() -> None:
    assert resolve_tournament_identifier("minibench") == "minibench"
    assert resolve_tournament_identifier("33228") == "minibench"
    assert resolve_tournament_identifier("animal-futures") == "33016"
    assert resolve_tournament_identifier("33016") == "33016"
    assert resolve_tournament_identifier("custom-slug") == "custom-slug"
    with pytest.raises(TournamentNotOpenError):
        resolve_tournament_identifier("spring-2027", tournaments=[])
    assert (
        resolve_tournament_identifier(
            "spring-2027",
            tournaments=[{"id": 999, "slug": "spring-futureeval-2027", "name": "Spring 2027 FutureEval Bot Tournament"}],
        )
        == "spring-futureeval-2027"
    )


def test_has_active_forecast() -> None:
    assert has_active_forecast({"my_forecasts": {"latest": {"end_time": None}}}) is True
    assert has_active_forecast({"my_forecasts": {"latest": {"end_time": "2026-01-01T00:00:00Z"}}}) is False
    assert has_active_forecast({}) is False


def test_build_forecast_payload_validation() -> None:
    assert build_forecast_payload("binary", probability_yes=0.43219) == {"probability_yes": 0.4322}
    with pytest.raises(ValueError):
        build_forecast_payload("binary", probability_yes=0.0)
    mc = build_forecast_payload(
        "multiple_choice", probability_yes_per_category={"A": 0.6, "B": 0.4}
    )
    assert mc["probability_yes_per_category"]["A"] == 0.6
    with pytest.raises(ValueError):
        build_forecast_payload("multiple_choice", probability_yes_per_category={"A": 0.5, "B": 0.4})
    assert build_forecast_payload("numeric", continuous_cdf=[0.0, 1.0]) == {"continuous_cdf": [0.0, 1.0]}


def test_extract_open_questions_skips_notebooks_and_flattens_groups() -> None:
    posts = [
        {"id": 1, "title": "Notebook", "notebook": {"body": "info"}},
        {
            "id": 2,
            "title": "Single",
            "nr_forecasters": 42,
            "question": {"id": 20, "type": "binary", "status": "open", "title": "Q20"},
        },
        {
            "id": 3,
            "title": "Group",
            "group_of_questions": {
                "resolution_criteria": "Group criteria",
                "questions": [
                    {"id": 30, "type": "numeric", "status": "open", "label": "Sub A"},
                    {"id": 31, "type": "numeric", "status": "closed", "label": "Sub B"},
                ],
            },
        },
    ]
    qs = extract_open_questions(posts, tournament_slug="33016")
    assert [q.question_id for q in qs] == [20, 30]
    assert qs[1].resolution_criteria == "Group criteria"


def test_pagination_guard_stops_on_empty_next_page() -> None:
    client = MetaculusClient(min_interval_seconds=0.0)
    calls = []

    def fake_request(method: str, url: str, payload=None, require_auth: bool = False):
        calls.append(url)
        return {"results": [], "next": "https://www.metaculus.com/api/posts/?offset=50"}

    client._request_json = fake_request  # type: ignore[method-assign]
    assert client.fetch_posts("minibench", statuses="open") == []
    assert len(calls) == 1


def test_submit_forecast_with_comment_enforces_idempotency_and_min_length() -> None:
    client = MetaculusClient(token="dummy", min_interval_seconds=0.0)
    sent = []

    def fake_request(method: str, url: str, payload=None, require_auth: bool = False):
        sent.append((method, url, payload))
        return {"ok": True}

    client._request_json = fake_request  # type: ignore[method-assign]

    existing_q = _sample_question(my_forecasts={"latest": {"end_time": None}})
    res_skip = client.submit_forecast_with_comment(
        existing_q,
        {"probability_yes": 0.55},
        "x" * (MIN_COMMENT_LENGTH + 10),
        skip_existing=True,
    )
    assert res_skip["status"] == "skipped_existing"
    assert sent == []

    fresh_q = _sample_question()
    with pytest.raises(ValueError):
        client.submit_forecast_with_comment(fresh_q, {"probability_yes": 0.55}, "too short")
    assert sent == []

    long_comment = "Reasoning: " + ("historical base rate and dated evidence support moderate odds. " * 3)
    res_ok = client.submit_forecast_with_comment(fresh_q, {"probability_yes": 0.55}, long_comment)
    assert res_ok["status"] == "submitted"
    assert len(sent) == 2
    assert sent[0][1].endswith("/questions/forecast/")
    assert sent[0][2][0]["probability_yes"] == 0.55
    assert sent[1][1].endswith("/comments/create/")
    assert sent[1][2]["is_private"] is True
    assert sent[1][2]["included_forecast"] is True

from __future__ import annotations

import json

from futureeval.cdf import QuestionScaling, validate_metaculus_cdf
from futureeval.forecaster import (
    AnthropicClient,
    EnsembleForecaster,
    OfflineBaselineForecaster,
    OpenAICompatClient,
    extract_json_object,
)
from futureeval.metaculus_client import MIN_COMMENT_LENGTH, OpenQuestion
from futureeval.research import EvidenceDossier


class _ScriptedLLM:
    def __init__(self, responses: list[str], model_name: str = "mock-llm") -> None:
        self._responses = list(responses)
        self.model_name = model_name
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def _make_dossier(q: OpenQuestion) -> EvidenceDossier:
    return EvidenceDossier(
        question_id=q.question_id,
        post_id=q.post_id,
        title=q.question_title,
        query="test",
        entities=("Test",),
        resolution_criteria=q.resolution_criteria,
        fine_print="",
        close_time=q.close_time,
        horizon_days=30,
        retrieved_at="2026-12-26T00:00:00Z",
    )


def _make_q(qtype: str) -> OpenQuestion:
    if qtype == "multiple_choice":
        opts = ("Opt A", "Opt B", "Opt C")
        raw = {"id": 2, "type": qtype, "status": "open", "options": list(opts)}
    elif qtype in ("numeric", "discrete"):
        opts = ()
        raw = {
            "id": 3,
            "type": qtype,
            "status": "open",
            "scaling": {
                "range_min": 0.0,
                "range_max": 50.0,
                "open_lower_bound": True,
                "open_upper_bound": True,
                "inbound_outcome_count": 50 if qtype == "discrete" else 200,
                "zero_point": None,
            },
        }
    else:
        opts = ()
        raw = {"id": 1, "type": "binary", "status": "open"}
    return OpenQuestion(
        post_id=10,
        question_id=raw["id"],
        post_title=f"Sample {qtype}",
        question_title=f"Sample {qtype}",
        label="",
        qtype=qtype,
        status="open",
        unit="",
        open_time=None,
        close_time="2027-07-01T00:00:00Z",
        resolve_time=None,
        resolution_criteria="Clear criteria.",
        fine_print="",
        description="",
        options=opts,
        raw_question=raw,
    )


def test_extract_json_object_handles_fences_and_prose() -> None:
    raw = 'Here is my analysis:\n```json\n{"reasoning": "ok", "probability": 0.37}\n```\nDone.'
    assert extract_json_object(raw)["probability"] == 0.37


def test_ensemble_repair_retry_and_binary_pooling() -> None:
    q = _make_q("binary")
    # Persona 1 fails first with invalid text, then repairs; personas 2 & 3 succeed
    llm = _ScriptedLLM(
        [
            "not json yet",
            json.dumps({"reasoning": "Historical base rate is around thirty percent for similar bills.", "probability": 0.30}),
            json.dumps({"reasoning": "Current committee posture lowers near-term passage odds slightly.", "probability": 0.25}),
            json.dumps({"reasoning": "Red team flags uncertainty and avoids extreme low confidence.", "probability": 0.35}),
        ]
    )
    fc = EnsembleForecaster([llm], max_repair_retries=1)
    res = fc.forecast(q, _make_dossier(q))
    assert llm.calls == 4
    assert 0.24 <= res.payload["probability_yes"] <= 0.36
    assert len(res.comment) >= MIN_COMMENT_LENGTH


def test_ensemble_multiple_choice_and_numeric() -> None:
    q_mc = _make_q("multiple_choice")
    llm_mc = _ScriptedLLM(
        [json.dumps({"reasoning": "Balanced categorical evidence across options.", "probabilities": {"Opt A": 0.5, "Opt B": 0.3, "Opt C": 0.2}})]
    )
    res_mc = EnsembleForecaster([llm_mc]).forecast(q_mc, _make_dossier(q_mc))
    assert sum(res_mc.payload["probability_yes_per_category"].values()) == 1.0

    q_num = _make_q("numeric")
    llm_num = _ScriptedLLM(
        [
            json.dumps(
                {
                    "reasoning": "Centered on 25 with wide uncertainty.",
                    "quantiles": {"p5": 5, "p10": 10, "p25": 18, "p50": 25, "p75": 33, "p90": 40, "p95": 44},
                }
            )
        ]
    )
    res_num = EnsembleForecaster([llm_num]).forecast(q_num, _make_dossier(q_num))
    validate_metaculus_cdf(res_num.payload["continuous_cdf"], QuestionScaling.from_question(q_num.raw_question))


def test_provider_adapters_mock_transport() -> None:
    oai = OpenAICompatClient(
        api_key="k",
        model="m",
        base_url="https://example.com/v1",
        poster=lambda url, payload, headers: {"choices": [{"message": {"content": "ok-oai"}}]},
    )
    assert oai.complete("sys", "usr") == "ok-oai"

    ant = AnthropicClient(
        api_key="k",
        model="claude-test",
        poster=lambda url, payload, headers: {"content": [{"type": "text", "text": "ok-ant"}]},
    )
    assert ant.complete("sys", "usr") == "ok-ant"


def test_offline_baseline_valid_for_all_types() -> None:
    base = OfflineBaselineForecaster()
    for qt in ("binary", "multiple_choice", "numeric", "discrete"):
        q = _make_q(qt)
        res = base.forecast(q, _make_dossier(q))
        assert len(res.comment) >= MIN_COMMENT_LENGTH
        if qt in ("numeric", "discrete"):
            validate_metaculus_cdf(res.payload["continuous_cdf"], QuestionScaling.from_question(q.raw_question))

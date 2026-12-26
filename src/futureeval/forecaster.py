"""Pluggable multi-persona LLM ensemble forecaster with strict parsing and repair retries."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from futureeval.aggregation import pool_cdfs, pool_multiple_choice, trimmed_logit_pool
from futureeval.cdf import QuestionScaling, cdf_from_quantiles, cdf_quantiles, format_axis_value
from futureeval.metaculus_client import OpenQuestion, build_forecast_payload
from futureeval.research import EvidenceDossier

QUANTILE_KEYS: tuple[tuple[str, float], ...] = (
    ("p5", 0.05),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
)

PERSONAS: tuple[tuple[str, str], ...] = (
    (
        "outside_view",
        "You are the Outside-View Base-Rate Analyst. Start strictly from historical reference classes, "
        "base-rate frequencies, and time-horizon decay before updating on case-specific facts.",
    ),
    (
        "inside_view",
        "You are the Inside-View Evidence Synthesizer. Parse resolution criteria and fine print literally, "
        "weigh dated evidence snippets carefully, and model concrete causal drivers and edge cases.",
    ),
    (
        "red_team",
        "You are the Adversarial Red-Team and Calibration Auditor. Actively challenge base-rate neglect, "
        "scope insensitivity, narrative bias, and overconfidence; widen tails when evidence is thin.",
    ),
)


class LLMClient(Protocol):
    model_name: str

    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


def _default_post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class OpenAICompatClient:
    """Adapter for any OpenAI-compatible chat completions API (OpenAI, OpenRouter, Gemini, DeepSeek, Qwen)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        poster: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] = _default_post_json,
    ) -> None:
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._post = poster

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = self._post(url, payload, headers)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"Empty choices from OpenAI-compat endpoint {url}")
        return str((choices[0].get("message") or {}).get("content") or "")


class AnthropicClient:
    """Native adapter for the Anthropic Messages API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 1200,
        temperature: float = 0.2,
        poster: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] = _default_post_json,
    ) -> None:
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._post = poster

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/messages"
        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = self._post(url, payload, headers)
        blocks = data.get("content") or []
        texts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        if not texts:
            raise ValueError("Empty content blocks from Anthropic API")
        return "\n".join(texts)


def build_llm_clients_from_env() -> list[LLMClient]:
    """Construct configured LLM client(s) from environment variables."""
    clients: list[LLMClient] = []
    oai_key = (os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()
    oai_base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    models_raw = (os.environ.get("LLM_MODELS") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
    if oai_key:
        for model in [m.strip() for m in models_raw.split(",") if m.strip()]:
            clients.append(OpenAICompatClient(api_key=oai_key, model=model, base_url=oai_base))
    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if ant_key:
        ant_model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip()
        clients.append(AnthropicClient(api_key=ant_key, model=ant_model))
    return clients


@dataclass(frozen=True)
class PersonaEstimate:
    persona: str
    model: str
    reasoning: str
    probability: float | None = None
    probabilities: dict[str, float] | None = None
    quantiles: dict[float, float] | None = None


@dataclass(frozen=True)
class ForecastResult:
    post_id: int
    question_id: int
    post_title: str
    question_title: str
    qtype: str
    close_time: str | None
    payload: dict[str, Any]
    comment: str
    mode: str
    summary: str
    persona_estimates: tuple[PersonaEstimate, ...] = field(default_factory=tuple)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from raw model output (handles code fences)."""
    text = raw_text.strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    start = text.find("{")
    while start != -1:
        depth = 0
        for idx in range(start, len(text)):
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError(f"Could not extract valid JSON object from response: {text[:240]!r}")


def _build_question_prompt(question: OpenQuestion, dossier: EvidenceDossier) -> str:
    base = dossier.to_prompt_text()
    if question.qtype == "binary":
        return (
            f"{base}\n\n"
            "Return STRICT JSON only:\n"
            '{"reasoning": "concise rationale (3-6 sentences)", "probability": 0.42}\n'
            "where probability is a float in [0.001, 0.999]."
        )
    if question.qtype == "multiple_choice":
        opts_json = json.dumps(list(question.options))
        return (
            f"{base}\n\n"
            f"Options (exact keys): {opts_json}\n"
            "Return STRICT JSON only:\n"
            '{"reasoning": "concise rationale (3-6 sentences)", '
            '"probabilities": {"<exact option>": 0.25, ...}}\n'
            "Probabilities must be positive and sum to 1.0."
        )
    scaling = QuestionScaling.from_question(question.raw_question)
    return (
        f"{base}\n\n"
        f"Question type: {question.qtype} | unit: {question.unit or 'none'}\n"
        f"Range: [{scaling.range_min}, {scaling.range_max}] "
        f"(open_lower={scaling.open_lower_bound}, open_upper={scaling.open_upper_bound}, "
        f"zero_point={scaling.zero_point})\n"
        "Return STRICT JSON only:\n"
        '{"reasoning": "concise rationale (3-6 sentences)", '
        '"quantiles": {"p5": ..., "p10": ..., "p25": ..., "p50": ..., "p75": ..., "p90": ..., "p95": ...}}\n'
        "Quantile values must be finite and strictly increasing in the nominal unit above."
    )


def _parse_persona_response(question: OpenQuestion, persona: str, model: str, text: str) -> PersonaEstimate:
    obj = extract_json_object(text)
    reasoning = str(obj.get("reasoning") or "").strip()
    if not reasoning:
        raise ValueError("Missing non-empty 'reasoning' field")

    if question.qtype == "binary":
        raw_p = obj.get("probability")
        if raw_p is None:
            raise ValueError("Missing 'probability' field")
        p = float(raw_p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of [0, 1]: {p}")
        return PersonaEstimate(persona=persona, model=model, reasoning=reasoning, probability=p)

    if question.qtype == "multiple_choice":
        raw_map = obj.get("probabilities")
        if not isinstance(raw_map, dict):
            raise ValueError("Missing 'probabilities' object")
        cleaned: dict[str, float] = {}
        for opt in question.options:
            if opt not in raw_map:
                raise ValueError(f"Missing option key {opt!r}")
            val = float(raw_map[opt])
            if val < 0.0:
                raise ValueError(f"Negative probability for {opt!r}: {val}")
            cleaned[opt] = val
        if sum(cleaned.values()) <= 0.0:
            raise ValueError("Option probabilities sum to zero")
        return PersonaEstimate(persona=persona, model=model, reasoning=reasoning, probabilities=cleaned)

    raw_q = obj.get("quantiles")
    if not isinstance(raw_q, dict):
        raise ValueError("Missing 'quantiles' object")
    qmap: dict[float, float] = {}
    for key, prob in QUANTILE_KEYS:
        if key in raw_q:
            qmap[prob] = float(raw_q[key])
    if len(qmap) < 3:
        raise ValueError("Need at least 3 quantile keys (e.g. p10, p50, p90)")
    return PersonaEstimate(persona=persona, model=model, reasoning=reasoning, quantiles=qmap)


def _format_comment(
    question: OpenQuestion,
    summary: str,
    estimates: list[PersonaEstimate],
    dossier: EvidenceDossier,
    mode: str,
) -> str:
    lines = [
        f"Forecast rationale ({mode}) for: {question.question_title or question.post_title}",
        f"Summary: {summary}",
        f"Evidence retrieved at {dossier.retrieved_at} ({len(dossier.snippets)} snippet(s)).",
    ]
    for est in estimates:
        snippet = est.reasoning.replace("\n", " ").strip()[:380]
        lines.append(f"- {est.persona} ({est.model}): {snippet}")
    if dossier.snippets:
        urls = [s.url for s in dossier.snippets if s.url][:3]
        if urls:
            lines.append("Sources: " + ", ".join(urls))
    return "\n".join(lines)


class EnsembleForecaster:
    """Runs the 3-persona structured protocol across one or more pluggable LLM clients."""

    def __init__(
        self,
        clients: list[LLMClient],
        *,
        trim_frac: float = 0.0,
        extremize_d: float = 1.0,
        dirichlet_alpha: float = 0.02,
        max_repair_retries: int = 1,
    ) -> None:
        if not clients:
            raise ValueError("EnsembleForecaster requires at least one LLM client")
        self.clients = clients
        self.trim_frac = trim_frac
        self.extremize_d = extremize_d
        self.dirichlet_alpha = dirichlet_alpha
        self.max_repair_retries = max_repair_retries

    def _run_persona(
        self,
        client: LLMClient,
        persona: str,
        system_prompt: str,
        user_prompt: str,
        question: OpenQuestion,
    ) -> PersonaEstimate:
        prompt = user_prompt
        last_err: Exception | None = None
        for attempt in range(self.max_repair_retries + 1):
            raw = client.complete(system_prompt, prompt)
            try:
                return _parse_persona_response(question, persona, client.model_name, raw)
            except (ValueError, KeyError, TypeError) as exc:
                last_err = exc
                prompt = (
                    f"{user_prompt}\n\n"
                    f"Your previous response failed validation ({exc}). "
                    "Reply again with ONLY the requested valid JSON object."
                )
        assert last_err is not None
        raise last_err

    def forecast(self, question: OpenQuestion, dossier: EvidenceDossier) -> ForecastResult:
        user_prompt = _build_question_prompt(question, dossier)
        estimates: list[PersonaEstimate] = []
        errors: list[str] = []

        for client in self.clients:
            for persona, sys_prompt in PERSONAS:
                try:
                    estimates.append(self._run_persona(client, persona, sys_prompt, user_prompt, question))
                except Exception as exc:
                    errors.append(f"{client.model_name}/{persona}: {exc}")

        if not estimates:
            raise RuntimeError(f"All persona calls failed for question {question.question_id}: {errors}")

        if question.qtype == "binary":
            probs = [e.probability for e in estimates if e.probability is not None]
            agg_p = trimmed_logit_pool(
                probs,
                trim_frac=self.trim_frac,
                extremize_d=self.extremize_d,
                clamp=(0.005, 0.995),
            )
            payload = build_forecast_payload("binary", probability_yes=agg_p)
            summary = f"Pooled probability {agg_p:.1%} from {len(probs)} estimate(s) (d={self.extremize_d:.2f})."
        elif question.qtype == "multiple_choice":
            dists = [e.probabilities for e in estimates if e.probabilities is not None]
            agg_mc = pool_multiple_choice(
                dists,
                question.options,
                dirichlet_alpha=self.dirichlet_alpha,
                extremize_d=self.extremize_d,
            )
            payload = build_forecast_payload("multiple_choice", probability_yes_per_category=agg_mc)
            top = sorted(agg_mc.items(), key=lambda kv: kv[1], reverse=True)[:3]
            summary = "Top options: " + ", ".join(f"{k}={v:.1%}" for k, v in top) + "."
        else:
            scaling = QuestionScaling.from_question(question.raw_question)
            cdfs = [cdf_from_quantiles(e.quantiles, scaling) for e in estimates if e.quantiles]
            agg_cdf = pool_cdfs(cdfs, scaling)
            payload = build_forecast_payload(question.qtype, continuous_cdf=agg_cdf)
            qs = cdf_quantiles(agg_cdf, scaling, probs=(0.1, 0.5, 0.9))
            summary = (
                f"Median {format_axis_value(qs[0.5], scaling, question.unit)} "
                f"(80% range {format_axis_value(qs[0.1], scaling, question.unit)} to "
                f"{format_axis_value(qs[0.9], scaling, question.unit)})."
            )

        mode = f"llm_ensemble({len(estimates)})"
        comment = _format_comment(question, summary, estimates, dossier, mode)
        return ForecastResult(
            post_id=question.post_id,
            question_id=question.question_id,
            post_title=question.post_title,
            question_title=question.question_title,
            qtype=question.qtype,
            close_time=question.close_time,
            payload=payload,
            comment=comment,
            mode=mode,
            summary=summary,
            persona_estimates=tuple(estimates),
        )


class OfflineBaselineForecaster:
    """Deterministic uninformative baseline for dry-run schema verification without an LLM key."""

    def forecast(self, question: OpenQuestion, dossier: EvidenceDossier) -> ForecastResult:
        if question.qtype == "binary":
            p = 0.5
            payload = build_forecast_payload("binary", probability_yes=p)
            summary = "Offline neutral prior 50.0% (no LLM API key configured; dry-run only)."
            est = PersonaEstimate(
                persona="offline_prior",
                model="deterministic-baseline",
                reasoning=(
                    "Neutral 50% prior emitted strictly for pipeline and payload validation "
                    "when no LLM API key is configured. Do not submit baseline priors to live tournaments."
                ),
                probability=p,
            )
        elif question.qtype == "multiple_choice":
            n = len(question.options)
            uniform = [{opt: 1.0 / n for opt in question.options}]
            agg = pool_multiple_choice(uniform, question.options, dirichlet_alpha=0.0)
            payload = build_forecast_payload("multiple_choice", probability_yes_per_category=agg)
            summary = f"Offline uniform prior across {n} options ({1.0/n:.1%} each; dry-run only)."
            est = PersonaEstimate(
                persona="offline_prior",
                model="deterministic-baseline",
                reasoning=(
                    "Uniform categorical prior emitted strictly for pipeline and sum-to-1 validation "
                    "when no LLM API key is configured. Do not submit baseline priors to live tournaments."
                ),
                probabilities=agg,
            )
        else:
            scaling = QuestionScaling.from_question(question.raw_question)
            axis = scaling.x_axis()
            q_map = {
                0.05: float(axis[int(round(0.08 * (axis.size - 1)))]),
                0.10: float(axis[int(round(0.15 * (axis.size - 1)))]),
                0.25: float(axis[int(round(0.30 * (axis.size - 1)))]),
                0.50: float(axis[int(round(0.50 * (axis.size - 1)))]),
                0.75: float(axis[int(round(0.70 * (axis.size - 1)))]),
                0.90: float(axis[int(round(0.85 * (axis.size - 1)))]),
                0.95: float(axis[int(round(0.92 * (axis.size - 1)))]),
            }
            cdf = cdf_from_quantiles(q_map, scaling)
            qs = cdf_quantiles(cdf, scaling, probs=(0.1, 0.5, 0.9))
            payload = build_forecast_payload(question.qtype, continuous_cdf=cdf)
            summary = (
                f"Offline symmetric axis prior median {format_axis_value(qs[0.5], scaling, question.unit)} "
                f"(80% range {format_axis_value(qs[0.1], scaling, question.unit)} to "
                f"{format_axis_value(qs[0.9], scaling, question.unit)}; dry-run only)."
            )
            est = PersonaEstimate(
                persona="offline_prior",
                model="deterministic-baseline",
                reasoning=(
                    "Symmetric CDF spanning the question scaling grid emitted strictly for offline "
                    "CDF length, monotonicity, bound, and step validation when no LLM API key is set."
                ),
                quantiles=q_map,
            )

        comment = _format_comment(question, summary, [est], dossier, "offline_baseline_dry_run")
        return ForecastResult(
            post_id=question.post_id,
            question_id=question.question_id,
            post_title=question.post_title,
            question_title=question.question_title,
            qtype=question.qtype,
            close_time=question.close_time,
            payload=payload,
            comment=comment,
            mode="offline_baseline_dry_run",
            summary=summary,
            persona_estimates=(est,),
        )

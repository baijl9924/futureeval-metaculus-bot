"""Metaculus API v2 client with tournament aliases, backoff, idempotency, and comment support."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

METACULUS_API_BASE = "https://www.metaculus.com/api"
DEFAULT_USER_AGENT = "futureeval-metaculus-bot/0.1 (+https://github.com/baijl9924/futureeval-metaculus-bot)"

TOURNAMENT_ALIASES: dict[str, str] = {
    "minibench": "minibench",
    "33228": "minibench",
    "animal-futures": "33016",
    "33016": "33016",
    "fall-2026": "fall-futureeval-2026",
    "fall-futureeval-2026": "fall-futureeval-2026",
    "spring-2027": "spring-2027",
}

MIN_COMMENT_LENGTH = 120


class TournamentNotOpenError(RuntimeError):
    """Raised when a requested tournament alias (e.g. spring-2027) is not yet live."""


@dataclass(frozen=True)
class OpenQuestion:
    post_id: int
    question_id: int
    post_title: str
    question_title: str
    label: str
    qtype: str
    status: str
    unit: str
    open_time: str | None
    close_time: str | None
    resolve_time: str | None
    resolution_criteria: str
    fine_print: str
    description: str
    options: tuple[str, ...]
    raw_question: dict[str, Any]
    nr_forecasters: int = 0
    tournament_slug: str = ""


def resolve_tournament_identifier(name: str, tournaments: list[dict[str, Any]] | None = None) -> str:
    """Resolve user-friendly tournament aliases to live Metaculus slug or numeric ID."""
    key = name.strip().lower()
    if key == "spring-2027":
        if tournaments:
            for proj in tournaments:
                slug = str(proj.get("slug") or "")
                pname = str(proj.get("name") or "").lower()
                if "spring" in pname and "2027" in pname and ("futureeval" in pname or "aib" in slug):
                    return slug or str(proj["id"])
        raise TournamentNotOpenError(
            "Spring 2027 FutureEval tournament is not yet listed on /api/projects/tournaments/ "
            "(scheduled to open 2027-01-25). Pass an explicit slug once published."
        )
    return TOURNAMENT_ALIASES.get(key, name.strip())


def has_active_forecast(
    raw_question: dict[str, Any],
    *,
    min_refresh_hours: float | None = None,
    now: datetime | None = None,
) -> bool:
    """Return True if the authenticated bot already holds an active forecast on this question."""
    my_fc = raw_question.get("my_forecasts")
    if not isinstance(my_fc, dict):
        return False
    latest = my_fc.get("latest")
    if not isinstance(latest, dict):
        return False
    # end_time is None when the forecast is currently active.
    if latest.get("end_time") is not None:
        return False
    if min_refresh_hours is None:
        return True
    start_raw = latest.get("start_time")
    if start_raw is None:
        return True
    ref_now = now or datetime.now(timezone.utc)
    if isinstance(start_raw, (int, float)):
        start_dt = datetime.fromtimestamp(float(start_raw), tz=timezone.utc)
    else:
        try:
            start_dt = datetime.fromisoformat(str(start_raw).replace("Z", "+00:00"))
        except ValueError:
            return True
    age_hours = (ref_now - start_dt).total_seconds() / 3600.0
    return age_hours < min_refresh_hours


def build_forecast_payload(
    qtype: str,
    *,
    probability_yes: float | None = None,
    probability_yes_per_category: dict[str, float] | None = None,
    continuous_cdf: list[float] | None = None,
) -> dict[str, Any]:
    """Construct the exact Metaculus API v2 forecast payload for a question type."""
    if qtype == "binary":
        if probability_yes is None:
            raise ValueError("probability_yes is required for binary questions")
        p = float(probability_yes)
        if not (0.001 <= p <= 0.999):
            raise ValueError(f"probability_yes must be in [0.001, 0.999], got {p}")
        return {"probability_yes": round(p, 4)}
    if qtype == "multiple_choice":
        if not probability_yes_per_category:
            raise ValueError("probability_yes_per_category is required for multiple_choice questions")
        for opt, val in probability_yes_per_category.items():
            if not (0.001 <= float(val) <= 0.999):
                raise ValueError(f"Option {opt!r} probability {val} outside [0.001, 0.999]")
        total = sum(float(v) for v in probability_yes_per_category.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"multiple_choice probabilities must sum to 1.0, got {total}")
        return {
            "probability_yes_per_category": {
                str(k): float(v) for k, v in probability_yes_per_category.items()
            }
        }
    if qtype in ("numeric", "discrete", "date"):
        if continuous_cdf is None:
            raise ValueError(f"continuous_cdf is required for {qtype} questions")
        return {"continuous_cdf": continuous_cdf}
    raise ValueError(f"Unsupported Metaculus question type: {qtype!r}")


def extract_open_questions(
    posts: list[dict[str, Any]],
    tournament_slug: str = "",
) -> list[OpenQuestion]:
    """Extract open single and grouped questions from Metaculus API post objects."""
    out: list[OpenQuestion] = []
    for post in posts:
        if post.get("notebook"):
            continue
        post_id = int(post["id"])
        post_title = str(post.get("title") or "")
        nr = int(post.get("nr_forecasters") or 0)
        q = post.get("question")
        grp = post.get("group_of_questions")

        candidates: list[tuple[dict[str, Any], str, str, str]] = []
        if isinstance(q, dict):
            candidates.append(
                (
                    q,
                    str(q.get("resolution_criteria") or ""),
                    str(q.get("fine_print") or ""),
                    str(q.get("description") or ""),
                )
            )
        elif isinstance(grp, dict):
            g_res = str(grp.get("resolution_criteria") or "")
            g_fine = str(grp.get("fine_print") or "")
            g_desc = str(grp.get("description") or "")
            for sq in grp.get("questions") or []:
                if not isinstance(sq, dict):
                    continue
                candidates.append(
                    (
                        sq,
                        str(sq.get("resolution_criteria") or g_res),
                        str(sq.get("fine_print") or g_fine),
                        str(sq.get("description") or g_desc),
                    )
                )

        for sq, res_crit, fine_print, desc in candidates:
            if sq.get("status") != "open":
                continue
            out.append(
                OpenQuestion(
                    post_id=post_id,
                    question_id=int(sq["id"]),
                    post_title=post_title,
                    question_title=str(sq.get("title") or post_title),
                    label=str(sq.get("label") or ""),
                    qtype=str(sq.get("type") or ""),
                    status=str(sq.get("status") or ""),
                    unit=str(sq.get("unit") or ""),
                    open_time=sq.get("open_time"),
                    close_time=sq.get("scheduled_close_time"),
                    resolve_time=sq.get("scheduled_resolve_time"),
                    resolution_criteria=res_crit,
                    fine_print=fine_print,
                    description=desc,
                    options=tuple(str(o) for o in (sq.get("options") or [])),
                    raw_question=sq,
                    nr_forecasters=nr,
                    tournament_slug=tournament_slug,
                )
            )
    return out


class MetaculusClient:
    """Polite Metaculus API v2 client with throttling, pagination guards, and retries."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str = METACULUS_API_BASE,
        min_interval_seconds: float = 1.5,
        timeout: int = 30,
        max_retries: int = 4,
    ) -> None:
        env_tok = os.environ.get("METACULUS_TOKEN", "").strip()
        self.token = token if token is not None else (env_tok or None)
        self.base_url = base_url.rstrip("/")
        self.min_interval_seconds = min_interval_seconds
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _request_json(
        self,
        method: str,
        url: str,
        payload: Any = None,
        require_auth: bool = False,
    ) -> Any:
        if require_auth and not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for authenticated API requests")

        headers: dict[str, str] = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/json",
        }
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Token {self.token}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self._last_request_ts = time.monotonic()
                    body = resp.read().decode("utf-8", errors="replace")
                    return json.loads(body) if body.strip() else {}
            except urllib.error.HTTPError as exc:
                self._last_request_ts = time.monotonic()
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {exc.code} for {method} {url}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        wait = float(retry_after) if retry_after else 3.0 * (2 ** attempt)
                    except ValueError:
                        wait = 3.0 * (2 ** attempt)
                    time.sleep(min(max(wait, 1.5), 60.0))
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise

        assert last_err is not None
        raise last_err

    def list_tournaments(self) -> list[dict[str, Any]]:
        data = self._request_json("GET", f"{self.base_url}/projects/tournaments/")
        return data if isinstance(data, list) else list(data.get("results") or [])

    def get_tournament(self, tournament: str) -> dict[str, Any]:
        ident = resolve_tournament_identifier(tournament)
        if ident == "spring-2027":
            ident = resolve_tournament_identifier(tournament, self.list_tournaments())
        return self._request_json("GET", f"{self.base_url}/projects/tournaments/{urllib.parse.quote(ident)}/")

    def resolve_tournament(self, tournament: str) -> str:
        if tournament.strip().lower() == "spring-2027":
            return resolve_tournament_identifier(tournament, self.list_tournaments())
        return resolve_tournament_identifier(tournament)

    def fetch_posts(
        self,
        tournament: str,
        *,
        statuses: str | None = None,
        order_by: str | None = None,
        limit: int = 100,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        """Paginate tournament posts, stopping on empty pages or repeated URLs/IDs."""
        ident = self.resolve_tournament(tournament)
        params: dict[str, Any] = {"tournaments": ident, "limit": limit}
        if statuses:
            params["statuses"] = statuses
        if order_by:
            params["order_by"] = order_by
        url: str | None = f"{self.base_url}/posts/?{urllib.parse.urlencode(params)}"
        seen_urls: set[str] = set()
        seen_ids: set[int] = set()
        posts: list[dict[str, Any]] = []
        pages = 0

        while url and url not in seen_urls and pages < max_pages:
            seen_urls.add(url)
            pages += 1
            data = self._request_json("GET", url)
            batch = data.get("results") or []
            if not batch:
                break
            added = 0
            for post in batch:
                pid = int(post["id"])
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    posts.append(post)
                    added += 1
            if added == 0:
                break
            nxt = data.get("next")
            url = nxt if nxt and nxt != url else None
        return posts

    def fetch_open_questions(self, tournament: str) -> list[OpenQuestion]:
        ident = self.resolve_tournament(tournament)
        posts = self.fetch_posts(ident, statuses="open", limit=100)
        return extract_open_questions(posts, tournament_slug=ident)

    def submit_forecast(self, question_id: int, forecast_payload: dict[str, Any]) -> Any:
        body = [{"question": int(question_id), "source": "api", **forecast_payload}]
        return self._request_json(
            "POST",
            f"{self.base_url}/questions/forecast/",
            payload=body,
            require_auth=True,
        )

    def post_comment(
        self,
        post_id: int,
        text: str,
        *,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> Any:
        cleaned = text.strip()
        if len(cleaned) < MIN_COMMENT_LENGTH:
            raise ValueError(
                f"Reasoning comment must be at least {MIN_COMMENT_LENGTH} characters "
                f"(got {len(cleaned)}) to satisfy FutureEval anti-boilerplate rules."
            )
        body = {
            "on_post": int(post_id),
            "text": cleaned,
            "is_private": is_private,
            "included_forecast": included_forecast,
        }
        return self._request_json(
            "POST",
            f"{self.base_url}/comments/create/",
            payload=body,
            require_auth=True,
        )

    def submit_forecast_with_comment(
        self,
        question: OpenQuestion,
        forecast_payload: dict[str, Any],
        comment_text: str,
        *,
        is_private: bool = True,
        skip_existing: bool = True,
        min_refresh_hours: float | None = None,
    ) -> dict[str, Any]:
        """Idempotently submit a forecast and its required rationale comment."""
        if skip_existing and has_active_forecast(
            question.raw_question, min_refresh_hours=min_refresh_hours
        ):
            return {"status": "skipped_existing", "question_id": question.question_id}

        # Validate comment length before posting forecast so we never leave an orphan forecast.
        if len(comment_text.strip()) < MIN_COMMENT_LENGTH:
            raise ValueError(
                f"Refusing to submit forecast without >= {MIN_COMMENT_LENGTH}-char rationale comment"
            )
        fc_resp = self.submit_forecast(question.question_id, forecast_payload)
        cm_resp = self.post_comment(
            question.post_id,
            comment_text,
            is_private=is_private,
            included_forecast=True,
        )
        return {
            "status": "submitted",
            "question_id": question.question_id,
            "post_id": question.post_id,
            "forecast_response": fc_resp,
            "comment_response": cm_resp,
        }

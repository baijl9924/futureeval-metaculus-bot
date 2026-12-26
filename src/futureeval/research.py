"""Timestamped, anti-leakage multi-source evidence dossier builder.

Zero-cost live adapters (enabled without API keys):
- Wikipedia REST search and summary API
- Hacker News Algolia API
- arXiv Atom API
- DuckDuckGo Instant Answer API

Optional keyed adapters (auto-enabled when matching env vars are present):
- Perplexity (`PERPLEXITY_API_KEY`)
- Exa (`EXA_API_KEY`)
- Tavily (`TAVILY_API_KEY`)
- Serper (`SERPER_API_KEY`)
- AskNews (`ASKNEWS_API_KEY` or `ASKNEWS_CLIENT_ID` + `ASKNEWS_CLIENT_SECRET`)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

from futureeval.metaculus_client import DEFAULT_USER_AGENT, OpenQuestion

STOPWORDS = {
    "will", "what", "when", "where", "which", "would", "could", "should", "have",
    "has", "had", "been", "being", "their", "there", "these", "those", "from",
    "with", "into", "over", "under", "before", "after", "during", "between",
    "about", "total", "number", "many", "much", "percentage", "proportion",
    "average", "more", "than", "less", "reach", "least", "most", "year", "years",
    "global", "world", "top", "new", "other", "that", "this", "they", "them",
    "for", "and", "the", "are", "was", "were", "per", "any", "how",
}


@dataclass(frozen=True)
class EvidenceSnippet:
    source: str
    title: str
    url: str
    snippet: str
    retrieved_at: str
    published_at: str | None = None


@dataclass(frozen=True)
class EvidenceDossier:
    question_id: int
    post_id: int
    title: str
    query: str
    entities: tuple[str, ...]
    resolution_criteria: str
    fine_print: str
    close_time: str | None
    horizon_days: int | None
    retrieved_at: str
    snippets: tuple[EvidenceSnippet, ...] = field(default_factory=tuple)

    def to_prompt_text(self, max_chars: int = 8000) -> str:
        lines = [
            f"Question: {self.title}",
            f"Retrieved at (UTC): {self.retrieved_at}",
            f"Scheduled close: {self.close_time or 'unknown'} (horizon_days={self.horizon_days})",
            f"Key entities: {', '.join(self.entities) or 'none extracted'}",
            f"Resolution criteria: {self.resolution_criteria[:1800] or 'not provided'}",
        ]
        if self.fine_print.strip():
            lines.append(f"Fine print: {self.fine_print[:1000]}")
        if self.snippets:
            lines.append("\nTimestamped evidence snippets:")
            for idx, sn in enumerate(self.snippets, start=1):
                pub = sn.published_at or "unknown"
                entry = (
                    f"[{idx}] ({sn.source}, published={pub}, retrieved={sn.retrieved_at}) "
                    f"{sn.title} | {sn.url}\n    {sn.snippet}"
                )
                if sum(len(x) + 1 for x in lines) + len(entry) > max_chars:
                    break
                lines.append(entry)
        else:
            lines.append("\nNo external evidence snippets retrieved.")
        return "\n".join(lines)[:max_chars]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchAdapter(Protocol):
    name: str

    def search(self, query: str, max_results: int = 4) -> list[EvidenceSnippet]: ...


def extract_entities(text: str, max_entities: int = 8) -> tuple[str, ...]:
    """Extract likely proper nouns, acronyms, and high-signal content terms."""
    cleaned = re.sub(r"[`*_#\[\]()\"']", " ", text)
    # Multi-word capitalized phrases first
    phrases = re.findall(r"\b(?:[A-Z][a-zA-Z0-9&\-]+(?:\s+[A-Z][a-zA-Z0-9&\-]+){0,2})\b", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for ph in phrases:
        low = ph.strip().lower()
        if len(low) < 2 or low in STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            out.append(ph.strip())
            if len(out) >= max_entities:
                return tuple(out)
    # Fallback significant lowercase words
    words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9\-]{3,}\b", cleaned)
    for w in words:
        low = w.lower()
        if low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        out.append(w)
        if len(out) >= max_entities:
            break
    return tuple(out)


def build_search_query(question: OpenQuestion) -> str:
    """Build a compact search query from question title and extracted entities."""
    title = re.sub(r"\s+", " ", question.question_title or question.post_title).strip()
    entities = extract_entities(title, max_entities=6)
    if len(title) <= 95:
        return title
    return " ".join(entities) or title[:95]


def compute_horizon_days(close_time: str | None, now: datetime | None = None) -> int | None:
    if not close_time:
        return None
    ref = now or datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0, int((dt - ref).total_seconds() // 86400))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_get_text(url: str, headers: dict[str, str] | None = None, timeout: int = 12) -> str:
    hdr = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        hdr.update(headers)
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    hdr = {"User-Agent": DEFAULT_USER_AGENT, "Content-Type": "application/json"}
    if headers:
        hdr.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdr, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class WikipediaAdapter:
    name = "wikipedia"

    def __init__(self, getter: Callable[[str], str] = _http_get_text) -> None:
        self._get = getter

    def search(self, query: str, max_results: int = 3) -> list[EvidenceSnippet]:
        url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max_results,
                    "format": "json",
                }
            )
        )
        data = json.loads(self._get(url))
        now = _utc_now_iso()
        out: list[EvidenceSnippet] = []
        for item in (data.get("query") or {}).get("search") or []:
            title = str(item.get("title") or "")
            raw_snip = re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))
            page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            out.append(
                EvidenceSnippet(
                    source=self.name,
                    title=title,
                    url=page_url,
                    snippet=re.sub(r"\s+", " ", raw_snip).strip()[:400],
                    retrieved_at=now,
                    published_at=str(item.get("timestamp") or "") or None,
                )
            )
        return out


class HackerNewsAdapter:
    name = "hn_algolia"

    def __init__(self, getter: Callable[[str], str] = _http_get_text) -> None:
        self._get = getter

    def search(self, query: str, max_results: int = 3) -> list[EvidenceSnippet]:
        url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
            {"query": query, "hitsPerPage": max_results, "tags": "story"}
        )
        data = json.loads(self._get(url))
        now = _utc_now_iso()
        out: list[EvidenceSnippet] = []
        for hit in data.get("hits") or []:
            title = str(hit.get("title") or "")
            link = str(hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}")
            pts = hit.get("points")
            comments = hit.get("num_comments")
            out.append(
                EvidenceSnippet(
                    source=self.name,
                    title=title,
                    url=link,
                    snippet=f"HN story (points={pts}, comments={comments}): {title}",
                    retrieved_at=now,
                    published_at=str(hit.get("created_at") or "") or None,
                )
            )
        return out


class ArxivAdapter:
    name = "arxiv"

    def __init__(self, getter: Callable[[str], str] = _http_get_text) -> None:
        self._get = getter

    def search(self, query: str, max_results: int = 3) -> list[EvidenceSnippet]:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        xml_text = self._get(url)
        root = ET.fromstring(xml_text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        now = _utc_now_iso()
        out: list[EvidenceSnippet] = []
        for entry in root.findall("atom:entry", ns)[:max_results]:
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
            summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
            link = (entry.findtext("atom:id", "", ns) or "").strip()
            pub = (entry.findtext("atom:published", "", ns) or "").strip() or None
            out.append(
                EvidenceSnippet(
                    source=self.name,
                    title=title,
                    url=link,
                    snippet=summary[:400],
                    retrieved_at=now,
                    published_at=pub,
                )
            )
        return out


class DuckDuckGoInstantAdapter:
    name = "duckduckgo_instant"

    def __init__(self, getter: Callable[[str], str] = _http_get_text) -> None:
        self._get = getter

    def search(self, query: str, max_results: int = 3) -> list[EvidenceSnippet]:
        url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        )
        data = json.loads(self._get(url))
        now = _utc_now_iso()
        out: list[EvidenceSnippet] = []
        abstract = str(data.get("AbstractText") or "").strip()
        if abstract:
            out.append(
                EvidenceSnippet(
                    source=self.name,
                    title=str(data.get("Heading") or query),
                    url=str(data.get("AbstractURL") or ""),
                    snippet=abstract[:400],
                    retrieved_at=now,
                )
            )
        for topic in (data.get("RelatedTopics") or []):
            if len(out) >= max_results:
                break
            if isinstance(topic, dict) and topic.get("Text"):
                out.append(
                    EvidenceSnippet(
                        source=self.name,
                        title=str(topic.get("Text") or "")[:90],
                        url=str(topic.get("FirstURL") or ""),
                        snippet=str(topic.get("Text") or "")[:400],
                        retrieved_at=now,
                    )
                )
        return out[:max_results]


class TavilyAdapter:
    name = "tavily"

    def __init__(self, api_key: str, poster: Callable[..., dict[str, Any]] = _http_post_json) -> None:
        self.api_key = api_key
        self._post = poster

    def search(self, query: str, max_results: int = 4) -> list[EvidenceSnippet]:
        data = self._post(
            "https://api.tavily.com/search",
            {"api_key": self.api_key, "query": query, "max_results": max_results},
        )
        now = _utc_now_iso()
        return [
            EvidenceSnippet(
                source=self.name,
                title=str(r.get("title") or ""),
                url=str(r.get("url") or ""),
                snippet=str(r.get("content") or "")[:450],
                retrieved_at=now,
                published_at=str(r.get("published_date") or "") or None,
            )
            for r in (data.get("results") or [])[:max_results]
        ]


class ExaAdapter:
    name = "exa"

    def __init__(self, api_key: str, poster: Callable[..., dict[str, Any]] = _http_post_json) -> None:
        self.api_key = api_key
        self._post = poster

    def search(self, query: str, max_results: int = 4) -> list[EvidenceSnippet]:
        data = self._post(
            "https://api.exa.ai/search",
            {"query": query, "numResults": max_results, "contents": {"text": {"maxCharacters": 450}}},
            headers={"x-api-key": self.api_key},
        )
        now = _utc_now_iso()
        return [
            EvidenceSnippet(
                source=self.name,
                title=str(r.get("title") or ""),
                url=str(r.get("url") or ""),
                snippet=str(r.get("text") or "")[:450],
                retrieved_at=now,
                published_at=str(r.get("publishedDate") or "") or None,
            )
            for r in (data.get("results") or [])[:max_results]
        ]


class SerperAdapter:
    name = "serper"

    def __init__(self, api_key: str, poster: Callable[..., dict[str, Any]] = _http_post_json) -> None:
        self.api_key = api_key
        self._post = poster

    def search(self, query: str, max_results: int = 4) -> list[EvidenceSnippet]:
        data = self._post(
            "https://google.serper.dev/search",
            {"q": query, "num": max_results},
            headers={"X-API-KEY": self.api_key},
        )
        now = _utc_now_iso()
        return [
            EvidenceSnippet(
                source=self.name,
                title=str(r.get("title") or ""),
                url=str(r.get("link") or ""),
                snippet=str(r.get("snippet") or "")[:450],
                retrieved_at=now,
                published_at=str(r.get("date") or "") or None,
            )
            for r in (data.get("organic") or [])[:max_results]
        ]


class PerplexityAdapter:
    name = "perplexity"

    def __init__(self, api_key: str, poster: Callable[..., dict[str, Any]] = _http_post_json) -> None:
        self.api_key = api_key
        self._post = poster

    def search(self, query: str, max_results: int = 2) -> list[EvidenceSnippet]:
        data = self._post(
            "https://api.perplexity.ai/chat/completions",
            {
                "model": "sonar",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Summarize dated factual evidence relevant to: {query}",
                    }
                ],
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        now = _utc_now_iso()
        content = (
            ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ).strip()
        citations = data.get("citations") or []
        url = str(citations[0]) if citations else "https://www.perplexity.ai/"
        return [
            EvidenceSnippet(
                source=self.name,
                title=f"Perplexity Sonar brief: {query[:70]}",
                url=url,
                snippet=content[:1200],
                retrieved_at=now,
            )
        ] if content else []


class AskNewsAdapter:
    name = "asknews"

    def __init__(self, api_key: str, getter: Callable[..., str] = _http_get_text) -> None:
        self.api_key = api_key
        self._get = getter

    def search(self, query: str, max_results: int = 4) -> list[EvidenceSnippet]:
        url = "https://api.asknews.app/v1/news/search?" + urllib.parse.urlencode(
            {"query": query, "n_articles": max_results, "method": "kw"}
        )
        raw = self._get(url, headers={"Authorization": f"Bearer {self.api_key}"})
        data = json.loads(raw)
        now = _utc_now_iso()
        out: list[EvidenceSnippet] = []
        for art in (data.get("as_dicts") or [])[:max_results]:
            out.append(
                EvidenceSnippet(
                    source=self.name,
                    title=str(art.get("eng_title") or art.get("title") or ""),
                    url=str(art.get("article_url") or ""),
                    snippet=str(art.get("summary") or "")[:450],
                    retrieved_at=now,
                    published_at=str(art.get("pub_date") or "") or None,
                )
            )
        return out


def default_adapters() -> list[SearchAdapter]:
    """Assemble zero-cost adapters plus any keyed adapters present in env vars."""
    adapters: list[SearchAdapter] = [
        WikipediaAdapter(),
        HackerNewsAdapter(),
        ArxivAdapter(),
        DuckDuckGoInstantAdapter(),
    ]
    if os.environ.get("TAVILY_API_KEY", "").strip():
        adapters.insert(0, TavilyAdapter(os.environ["TAVILY_API_KEY"].strip()))
    if os.environ.get("EXA_API_KEY", "").strip():
        adapters.insert(0, ExaAdapter(os.environ["EXA_API_KEY"].strip()))
    if os.environ.get("SERPER_API_KEY", "").strip():
        adapters.insert(0, SerperAdapter(os.environ["SERPER_API_KEY"].strip()))
    if os.environ.get("PERPLEXITY_API_KEY", "").strip():
        adapters.insert(0, PerplexityAdapter(os.environ["PERPLEXITY_API_KEY"].strip()))
    if os.environ.get("ASKNEWS_API_KEY", "").strip():
        adapters.insert(0, AskNewsAdapter(os.environ["ASKNEWS_API_KEY"].strip()))
    return adapters


def deduplicate_snippets(
    snippets: list[EvidenceSnippet],
    *,
    token_budget: int = 1600,
    cutoff_iso: str | None = None,
) -> list[EvidenceSnippet]:
    """Deduplicate by URL/snippet fingerprint, enforce optional anti-leakage cutoff, trim budget."""
    seen_keys: set[str] = set()
    kept: list[EvidenceSnippet] = []
    char_budget = max(200, int(token_budget * 4))
    used_chars = 0

    for sn in snippets:
        if cutoff_iso and sn.published_at and sn.published_at[:10] > cutoff_iso[:10]:
            continue
        norm_url = sn.url.strip().lower().rstrip("/")
        fp = hashlib.sha1(re.sub(r"\W+", " ", sn.snippet.lower()).strip()[:160].encode("utf-8")).hexdigest()
        key = norm_url if norm_url else fp
        if key in seen_keys or fp in seen_keys:
            continue
        cost = len(sn.title) + len(sn.snippet) + len(sn.url) + 64
        if used_chars + cost > char_budget and kept:
            break
        seen_keys.add(key)
        seen_keys.add(fp)
        kept.append(sn)
        used_chars += cost
    return kept


def build_evidence_dossier(
    question: OpenQuestion,
    *,
    adapters: list[SearchAdapter] | None = None,
    max_results_per_adapter: int = 3,
    token_budget: int = 1600,
    cutoff_iso: str | None = None,
    enabled: bool = True,
) -> EvidenceDossier:
    """Gather a timestamped, deduplicated evidence dossier for one question."""
    query = build_search_query(question)
    entities = extract_entities(f"{question.question_title} {question.resolution_criteria[:400]}")
    now = datetime.now(timezone.utc)
    collected: list[EvidenceSnippet] = []
    if enabled:
        for adapter in adapters if adapters is not None else default_adapters():
            try:
                collected.extend(adapter.search(query, max_results=max_results_per_adapter))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ET.ParseError, OSError, ValueError):
                continue
    deduped = deduplicate_snippets(collected, token_budget=token_budget, cutoff_iso=cutoff_iso)
    return EvidenceDossier(
        question_id=question.question_id,
        post_id=question.post_id,
        title=question.question_title or question.post_title,
        query=query,
        entities=entities,
        resolution_criteria=question.resolution_criteria,
        fine_print=question.fine_print,
        close_time=question.close_time,
        horizon_days=compute_horizon_days(question.close_time, now=now),
        retrieved_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        snippets=tuple(deduped),
    )

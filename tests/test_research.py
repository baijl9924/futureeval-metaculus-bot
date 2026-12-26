from __future__ import annotations

import json

from futureeval.metaculus_client import OpenQuestion
from futureeval.research import (
    ArxivAdapter,
    EvidenceSnippet,
    HackerNewsAdapter,
    WikipediaAdapter,
    build_evidence_dossier,
    deduplicate_snippets,
    extract_entities,
)


class _StubAdapter:
    name = "stub"

    def __init__(self, items: list[EvidenceSnippet]) -> None:
        self._items = items

    def search(self, query: str, max_results: int = 3) -> list[EvidenceSnippet]:
        return self._items[:max_results]


def test_extract_entities_and_dedup_cutoff() -> None:
    ents = extract_entities("Will Nueva Pescanova gain EU approval before 2027?")
    assert any("Nueva Pescanova" in e for e in ents)

    snips = [
        EvidenceSnippet("s1", "A", "https://example.com/1/", "First unique evidence snippet.", "2026-12-26T00:00:00Z", "2026-12-01"),
        EvidenceSnippet("s2", "A dup", "https://example.com/1", "Duplicate URL snippet.", "2026-12-26T00:00:00Z", "2026-12-02"),
        EvidenceSnippet("s3", "Leak", "https://example.com/future", "Post-cutoff item.", "2026-12-26T00:00:00Z", "2027-01-15"),
        EvidenceSnippet("s4", "B", "https://example.com/2", "Second valid snippet.", "2026-12-26T00:00:00Z", "2026-12-10"),
    ]
    out = deduplicate_snippets(snips, token_budget=500, cutoff_iso="2026-12-26")
    assert [s.url for s in out] == ["https://example.com/1/", "https://example.com/2"]


def test_zero_cost_adapters_parse_payloads() -> None:
    wiki = WikipediaAdapter(
        getter=lambda url: json.dumps(
            {"query": {"search": [{"title": "Octopus", "snippet": "<b>Octopus</b> farming", "timestamp": "2026-11-01T00:00:00Z"}]}}
        )
    )
    w_res = wiki.search("octopus farming")
    assert len(w_res) == 1 and w_res[0].snippet == "Octopus farming"

    hn = HackerNewsAdapter(
        getter=lambda url: json.dumps(
            {"hits": [{"title": "AI welfare report", "url": "https://ex.com/ai", "points": 42, "num_comments": 5, "created_at": "2026-12-01T00:00:00Z"}]}
        )
    )
    assert hn.search("ai welfare")[0].url == "https://ex.com/ai"

    arxiv = ArxivAdapter(
        getter=lambda url: (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            "<id>http://arxiv.org/abs/2601.00001</id>"
            "<title>Animal Welfare Benchmarks</title>"
            "<summary>Evaluating frontier models.</summary>"
            "<published>2026-01-01T00:00:00Z</published>"
            "</entry></feed>"
        )
    )
    assert "Animal Welfare" in arxiv.search("animal welfare")[0].title


def test_build_evidence_dossier_prompt_text() -> None:
    q = OpenQuestion(
        post_id=1,
        question_id=2,
        post_title="Will Save Our Bacon Act pass?",
        question_title="Will Save Our Bacon Act pass?",
        label="",
        qtype="binary",
        status="open",
        unit="",
        open_time=None,
        close_time="2027-07-01T00:00:00Z",
        resolve_time=None,
        resolution_criteria="Resolves Yes if signed into law.",
        fine_print="Includes federal enactment only.",
        description="",
        options=(),
        raw_question={},
    )
    sn = EvidenceSnippet("stub", "Bill status", "https://congress.gov/bill", "Introduced in committee.", "2026-12-26T00:00:00Z", "2026-10-01")
    dossier = build_evidence_dossier(q, adapters=[_StubAdapter([sn])], token_budget=600)
    txt = dossier.to_prompt_text()
    assert "Bill status" in txt
    assert "Fine print:" in txt

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse


SourceStatus = Literal["success", "empty", "blocked", "unavailable", "error"]
ResearchDepth = Literal["quick", "standard", "deep"]
ClaimCategory = Literal[
    "positioning",
    "messaging",
    "audience",
    "pricing",
    "differentiation",
    "proof_point",
    "launch",
    "announcement",
    "product_update",
    "partnership",
    "event",
]
ConfidenceLevel = Literal["low", "medium", "high"]


def _normalize_domain(value: str) -> str:
    candidate = value.strip().lower()
    if "://" in candidate:
        parsed = urlparse(candidate)
        return parsed.netloc or parsed.path
    return candidate.split("/")[0]


@dataclass(frozen=True)
class ResearchTarget:
    competitor: str
    domain: str
    homepage_url: str

    @classmethod
    def from_competitor(cls, competitor_or_domain: str) -> "ResearchTarget":
        raw_value = competitor_or_domain.strip()
        normalized = _normalize_domain(raw_value)
        is_domain_like = "." in normalized
        domain = normalized if is_domain_like else ""
        homepage_url = f"https://{domain}" if domain else ""
        return cls(
            competitor=raw_value,
            domain=domain,
            homepage_url=homepage_url,
        )


@dataclass(frozen=True)
class ResearchRequest:
    competitor: str
    domain: str | None = None
    research_goal: str = "Understand the competitor's public-facing marketing strategy."
    focus_areas: list[str] = field(default_factory=list)
    preferred_sources: list[str] = field(default_factory=list)
    questions_to_answer: list[str] = field(default_factory=list)
    depth: ResearchDepth = "standard"
    constraints: list[str] = field(default_factory=lambda: ["public information only"])

    def to_target(self) -> ResearchTarget:
        if not self.domain:
            return ResearchTarget.from_competitor(self.competitor)

        normalized_domain = _normalize_domain(self.domain)
        return ResearchTarget(
            competitor=self.competitor,
            domain=normalized_domain,
            homepage_url=f"https://{normalized_domain}",
        )

    def requested_sources(self, available_sources: list[str]) -> list[str]:
        requested = self.preferred_sources or self._infer_sources(available_sources)
        if not requested:
            requested = available_sources

        deduped: list[str] = []
        for source_name in requested:
            if source_name in available_sources and source_name not in deduped:
                deduped.append(source_name)
        return deduped

    def focus_keywords(self) -> list[str]:
        raw_terms = [self.research_goal, *self.focus_areas, *self.questions_to_answer]
        keywords: list[str] = []
        seen: set[str] = set()

        for term in raw_terms:
            for token in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", term.lower()):
                if token not in seen:
                    seen.add(token)
                    keywords.append(token)

        return keywords

    def _infer_sources(self, available_sources: list[str]) -> list[str]:
        text = " ".join(
            [self.research_goal, *self.focus_areas, *self.questions_to_answer]
        ).lower()
        inferred: list[str] = []

        def maybe_add(source_name: str, tokens: tuple[str, ...]) -> None:
            if source_name in available_sources and any(token in text for token in tokens):
                inferred.append(source_name)

        maybe_add("website", ("pricing", "positioning", "homepage", "product", "compare"))
        maybe_add("press", ("launch", "announcement", "press", "news", "recent", "release", "update"))
        maybe_add("social", ("social", "linkedin", "post", "content", "theme"))
        maybe_add("ads", ("ad", "ads", "campaign", "creative", "paid", "cta"))
        return inferred


@dataclass
class CollectedDocument:
    url: str
    final_url: str
    title: str
    fetched_at: str
    page_type: str
    content_text: str
    discovered_urls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    claim_text: str
    claim_category: ClaimCategory
    source_url: str
    page_type: str
    supporting_snippet: str
    confidence: ConfidenceLevel
    source_date: str | None = None
    theme_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Claim":
        return cls(
            claim_text=payload["claim_text"],
            claim_category=payload["claim_category"],
            source_url=payload["source_url"],
            page_type=payload["page_type"],
            supporting_snippet=payload["supporting_snippet"],
            confidence=payload["confidence"],
            source_date=payload.get("source_date"),
            theme_tags=list(payload.get("theme_tags", [])),
        )


@dataclass
class SourceResult:
    source_name: str
    status: SourceStatus
    collected_at: str
    documents: list[CollectedDocument] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(
        cls,
        source_name: str,
        note: str,
        collected_at: str | None = None,
    ) -> "SourceResult":
        from igma_agent.models import utc_now

        return cls(
            source_name=source_name,
            status="unavailable",
            collected_at=collected_at or utc_now(),
            notes=[note],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "status": self.status,
            "collected_at": self.collected_at,
            "documents": [document.to_dict() for document in self.documents],
            "notes": self.notes,
            "metadata": self.metadata,
        }


@dataclass
class ResearchReport:
    target: ResearchTarget
    created_at: str
    results: list[SourceResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": asdict(self.target),
            "created_at": self.created_at,
            "results": [result.to_dict() for result in self.results],
        }


@dataclass
class AnalyzedSourceResult:
    source_name: str
    collection_status: SourceStatus
    analyzed_at: str
    summary: str
    claims: list[Claim] = field(default_factory=list)
    key_findings: list[str] = field(default_factory=list)
    notable_gaps: list[str] = field(default_factory=list)
    confidence: ConfidenceLevel = "low"
    documents_used: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "collection_status": self.collection_status,
            "analyzed_at": self.analyzed_at,
            "summary": self.summary,
            "claims": [claim.to_dict() for claim in self.claims],
            "key_findings": self.key_findings,
            "notable_gaps": self.notable_gaps,
            "confidence": self.confidence,
            "documents_used": self.documents_used,
            "notes": self.notes,
            "metadata": self.metadata,
        }


@dataclass
class WebsiteAnalysisResult:
    competitor: str
    analyzed_at: str
    claims: list[Claim] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "competitor": self.competitor,
            "analyzed_at": self.analyzed_at,
            "claims": [claim.to_dict() for claim in self.claims],
            "notes": self.notes,
        }


@dataclass
class ResearchToolResult:
    request: ResearchRequest
    report: ResearchReport
    analyses: list[AnalyzedSourceResult]
    completed_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": asdict(self.request),
            "report": self.report.to_dict(),
            "analyses": [analysis.to_dict() for analysis in self.analyses],
            "completed_at": self.completed_at,
        }


@dataclass
class BriefSynthesis:
    synthesized_at: str
    summary: str
    reinforcing_signals: list[str] = field(default_factory=list)
    contradictory_signals: list[str] = field(default_factory=list)
    missing_signals: list[str] = field(default_factory=list)
    next_questions: list[str] = field(default_factory=list)
    source_coverage: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BriefSynthesis":
        return cls(
            synthesized_at=payload["synthesized_at"],
            summary=payload["summary"],
            reinforcing_signals=list(payload.get("reinforcing_signals", [])),
            contradictory_signals=list(payload.get("contradictory_signals", [])),
            missing_signals=list(payload.get("missing_signals", [])),
            next_questions=list(payload.get("next_questions", [])),
            source_coverage=dict(payload.get("source_coverage", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompetitorBriefState:
    competitor: str | None
    domain: str | None
    created_at: str
    updated_at: str
    latest_completed_at: str | None = None
    research_goals: list[str] = field(default_factory=list)
    focus_areas: list[str] = field(default_factory=list)
    source_summaries: list[dict[str, Any]] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    synthesis: BriefSynthesis | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CompetitorBriefState":
        return cls(
            competitor=payload.get("competitor"),
            domain=payload.get("domain"),
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
            latest_completed_at=payload.get("latest_completed_at"),
            research_goals=list(payload.get("research_goals", [])),
            focus_areas=list(payload.get("focus_areas", [])),
            source_summaries=list(payload.get("source_summaries", [])),
            claims=[Claim.from_dict(item) for item in payload.get("claims", [])],
            notes=list(payload.get("notes", [])),
            synthesis=(
                BriefSynthesis.from_dict(payload["synthesis"])
                if payload.get("synthesis")
                else None
            ),
        )

    def merge_research_result(self, result: ResearchToolResult) -> None:
        self.competitor = result.request.competitor or self.competitor
        self.domain = result.request.domain or self.domain
        self.updated_at = result.completed_at
        self.latest_completed_at = result.completed_at

        if result.request.research_goal and result.request.research_goal not in self.research_goals:
            self.research_goals.append(result.request.research_goal)

        for focus_area in result.request.focus_areas:
            if focus_area not in self.focus_areas:
                self.focus_areas.append(focus_area)

        seen_claim_keys = {
            (claim.claim_text, claim.source_url, claim.claim_category)
            for claim in self.claims
        }
        for analysis in result.analyses:
            self.source_summaries.append(
                {
                    "source_name": analysis.source_name,
                    "collection_status": analysis.collection_status,
                    "analyzed_at": analysis.analyzed_at,
                    "summary": analysis.summary,
                    "claim_count": len(analysis.claims),
                    "coverage_level": analysis.metadata.get("coverage_level"),
                    "key_findings": list(analysis.key_findings),
                    "notable_gaps": list(analysis.notable_gaps),
                    "confidence": analysis.confidence,
                    "documents_used": list(analysis.documents_used),
                    "notes": list(analysis.notes),
                    "metadata": dict(analysis.metadata),
                }
            )
            for note in analysis.notes:
                if note not in self.notes:
                    self.notes.append(note)

            for claim in analysis.claims:
                claim_key = (claim.claim_text, claim.source_url, claim.claim_category)
                if claim_key not in seen_claim_keys:
                    self.claims.append(claim)
                    seen_claim_keys.add(claim_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "competitor": self.competitor,
            "domain": self.domain,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "latest_completed_at": self.latest_completed_at,
            "research_goals": self.research_goals,
            "focus_areas": self.focus_areas,
            "source_summaries": self.source_summaries,
            "claims": [claim.to_dict() for claim in self.claims],
            "notes": self.notes,
            "synthesis": self.synthesis.to_dict() if self.synthesis else None,
        }

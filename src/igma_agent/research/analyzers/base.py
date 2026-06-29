from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Iterable

from igma_agent.models import utc_now
from igma_agent.research.models import (
    AnalyzedSourceResult,
    Claim,
    ConfidenceLevel,
    ResearchRequest,
    ResearchTarget,
    SourceResult,
)
from igma_agent.services import LLMService


SourceAnalyzer = Callable[
    [ResearchTarget, SourceResult, ResearchRequest, LLMService | None],
    AnalyzedSourceResult,
]


@dataclass
class AnalyzerRegistry:
    _analyzers: dict[str, SourceAnalyzer] = field(default_factory=dict)

    def register(self, source_name: str, analyzer: SourceAnalyzer) -> None:
        self._analyzers[source_name] = analyzer

    def get(self, source_name: str) -> SourceAnalyzer | None:
        return self._analyzers.get(source_name)

    def analyze(
        self,
        *,
        target: ResearchTarget,
        source_result: SourceResult,
        request: ResearchRequest,
        llm_service: LLMService | None = None,
    ) -> AnalyzedSourceResult:
        analyzer = self.get(source_result.source_name)
        if analyzer is None:
            return AnalyzedSourceResult(
                source_name=source_result.source_name,
                collection_status=source_result.status,
                analyzed_at=utc_now(),
                summary=f"No analyzer is registered for source '{source_result.source_name}'.",
                notes=list(source_result.notes),
                metadata={"documents_collected": len(source_result.documents)},
            )

        return analyzer(target, source_result, request, llm_service)

    @classmethod
    def with_defaults(cls) -> "AnalyzerRegistry":
        from igma_agent.research.analyzers.ads_analysis import analyze_ads_source
        from igma_agent.research.analyzers.press_analysis import analyze_press_source
        from igma_agent.research.analyzers.social_analysis import analyze_social_source
        from igma_agent.research.analyzers.web_analysis import analyze_website_source

        registry = cls()
        registry.register("website", analyze_website_source)
        registry.register("press", analyze_press_source)
        registry.register("social", analyze_social_source)
        registry.register("ads", analyze_ads_source)
        return registry


def build_key_findings(claims: list[Claim], *, limit: int = 3) -> list[str]:
    findings: list[str] = []
    seen: set[str] = set()
    for claim in claims:
        if claim.claim_text in seen:
            continue
        seen.add(claim.claim_text)
        findings.append(claim.claim_text)
        if len(findings) >= limit:
            break
    return findings


def infer_overall_confidence(
    *,
    collection_status: str,
    claims: list[Claim],
    documents: list[str],
    notes: Iterable[str] = (),
) -> ConfidenceLevel:
    if collection_status != "success" or not documents:
        return "low"
    if not claims:
        return "low"

    note_text = " ".join(notes).lower()
    high_claims = sum(1 for claim in claims if claim.confidence == "high")
    medium_claims = sum(1 for claim in claims if claim.confidence == "medium")

    if "limited coverage" in note_text or "thin coverage" in note_text:
        return "medium" if high_claims >= 2 else "low"
    if "fallback" in note_text or "low confidence" in note_text:
        return "medium" if high_claims >= 2 else "low"
    if high_claims >= 2 or (high_claims >= 1 and len(documents) >= 2):
        return "high"
    if medium_claims or high_claims:
        return "medium"
    return "low"


def summarize_documents_used(source_result: SourceResult, *, limit: int = 5) -> list[str]:
    documents_used: list[str] = []
    for document in source_result.documents:
        if document.final_url not in documents_used:
            documents_used.append(document.final_url)
        if len(documents_used) >= limit:
            break
    return documents_used

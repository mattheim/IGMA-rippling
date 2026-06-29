from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from igma_agent.models import utc_now
from igma_agent.research.models import (
    AnalyzedSourceResult,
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

from __future__ import annotations

from igma_agent.models import utc_now
from igma_agent.research.analyzers import AnalyzerRegistry
from igma_agent.research.coordinator import ResearchCoordinator
from igma_agent.research.models import ResearchRequest, ResearchToolResult
from igma_agent.services import LLMService


class ResearchTool:
    """Collects public data and routes each source into the matching analyzer."""

    def __init__(
        self,
        coordinator: ResearchCoordinator | None = None,
        analyzer_registry: AnalyzerRegistry | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self._coordinator = coordinator or ResearchCoordinator()
        self._analyzers = analyzer_registry or AnalyzerRegistry.with_defaults()
        self._llm_service = llm_service

    def run(self, request: ResearchRequest) -> ResearchToolResult:
        target = request.to_target()
        sources = request.requested_sources(self._coordinator.available_sources())
        report = self._coordinator.collect(target=target, sources=sources, request=request)
        analyses = [
            self._analyzers.analyze(
                target=target,
                source_result=result,
                request=request,
                llm_service=self._llm_service,
            )
            for result in report.results
        ]
        return ResearchToolResult(
            request=request,
            report=report,
            analyses=analyses,
            completed_at=utc_now(),
        )

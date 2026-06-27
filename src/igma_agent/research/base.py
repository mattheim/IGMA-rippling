from __future__ import annotations

from abc import ABC, abstractmethod

from igma_agent.research.models import ResearchRequest, ResearchTarget, SourceResult


class SourceCollector(ABC):
    """Contract for a public-source collector."""

    source_name: str

    @abstractmethod
    def collect(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None = None,
    ) -> SourceResult:
        raise NotImplementedError

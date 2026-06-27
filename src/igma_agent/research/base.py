from __future__ import annotations

from abc import ABC, abstractmethod

from igma_agent.research.models import ResearchTarget, SourceResult


class SourceCollector(ABC):
    """Contract for a public-source collector."""

    source_name: str

    @abstractmethod
    def collect(self, target: ResearchTarget) -> SourceResult:
        raise NotImplementedError

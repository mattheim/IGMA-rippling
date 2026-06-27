from __future__ import annotations

from collections.abc import Iterable

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.collectors.ads import AdsLibraryCollector
from igma_agent.research.collectors.press import PressCollector
from igma_agent.research.collectors.social import SocialCollector
from igma_agent.research.collectors.website import WebsiteCollector
from igma_agent.research.models import ResearchReport, ResearchRequest, ResearchTarget, SourceResult


class ResearchCoordinator:
    """Collects public-source data across the registered source collectors."""

    def __init__(self, collectors: Iterable[SourceCollector] | None = None) -> None:
        configured = list(collectors) if collectors is not None else self._default_collectors()
        self._collectors = {collector.source_name: collector for collector in configured}

    def available_sources(self) -> list[str]:
        return list(self._collectors.keys())

    def collect(
        self,
        target: ResearchTarget,
        sources: list[str] | None = None,
        request: ResearchRequest | None = None,
    ) -> ResearchReport:
        requested = sources or self.available_sources()
        results: list[SourceResult] = []

        for source_name in requested:
            collector = self._collectors.get(source_name)
            if collector is None:
                results.append(
                    SourceResult.unavailable(
                        source_name=source_name,
                        note=f"No collector is registered for source '{source_name}'.",
                    )
                )
                continue

            results.append(collector.collect(target, request=request))

        return ResearchReport(
            target=target,
            created_at=utc_now(),
            results=results,
        )

    def _default_collectors(self) -> list[SourceCollector]:
        return [
            WebsiteCollector(),
            PressCollector(),
            SocialCollector(),
            AdsLibraryCollector(),
        ]

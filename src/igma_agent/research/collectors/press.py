from __future__ import annotations

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import ResearchRequest, ResearchTarget, SourceResult


class PressCollector(SourceCollector):
    source_name = "press"

    def collect(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None = None,
    ) -> SourceResult:
        return SourceResult(
            source_name=self.source_name,
            status="unavailable",
            collected_at=utc_now(),
            notes=[
                (
                    "Press/news collector is scaffolded but not implemented in this step. "
                    "It will eventually inspect newsroom, launch, and announcement surfaces."
                )
            ],
            metadata={"target_domain": target.domain},
        )

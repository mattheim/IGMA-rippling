from __future__ import annotations

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import ResearchRequest, ResearchTarget, SourceResult


class SocialCollector(SourceCollector):
    source_name = "social"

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
                    "Social collector is scaffolded but not implemented in this step. "
                    "It will eventually handle public social content and content-theme sampling."
                )
            ],
            metadata={"target_domain": target.domain},
        )

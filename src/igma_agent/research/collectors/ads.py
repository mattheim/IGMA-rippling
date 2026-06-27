from __future__ import annotations

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import ResearchRequest, ResearchTarget, SourceResult


class AdsLibraryCollector(SourceCollector):
    source_name = "ads"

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
                    "Ads collector is a placeholder in this step. Later work should add "
                    "public integrations for Meta Ad Library and Google Ads Transparency Center."
                )
            ],
            metadata={"target_domain": target.domain},
        )

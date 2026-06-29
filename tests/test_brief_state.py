from __future__ import annotations

import unittest

from igma_agent.models import utc_now
from igma_agent.research.models import (
    AnalyzedSourceResult,
    Claim,
    CompetitorBriefState,
    ResearchReport,
    ResearchRequest,
    ResearchTarget,
    ResearchToolResult,
)


class BriefStateTests(unittest.TestCase):
    def test_merge_research_result_persists_source_level_analysis_summary(self) -> None:
        state = CompetitorBriefState(
            competitor="Acme",
            domain="acme.com",
            created_at=utc_now(),
            updated_at=utc_now(),
        )

        result = ResearchToolResult(
            request=ResearchRequest(
                competitor="Acme",
                domain="acme.com",
                research_goal="Understand Acme positioning",
                focus_areas=["positioning"],
                preferred_sources=["website"],
            ),
            report=ResearchReport(
                target=ResearchTarget.from_competitor("acme.com"),
                created_at=utc_now(),
                results=[],
            ),
            analyses=[
                AnalyzedSourceResult(
                    source_name="website",
                    collection_status="success",
                    analyzed_at=utc_now(),
                    summary="Website analysis found 2 claims.",
                    claims=[
                        Claim(
                            claim_text="Acme frames itself as an all-in-one payroll and HR platform.",
                            claim_category="positioning",
                            source_url="https://acme.com/",
                            page_type="homepage",
                            supporting_snippet="All-in-one payroll and HR.",
                            confidence="high",
                            theme_tags=["all-in-one"],
                        )
                    ],
                    key_findings=["Acme frames itself as an all-in-one payroll and HR platform."],
                    notable_gaps=["Website coverage is thin and may miss product or pricing context."],
                    confidence="high",
                    documents_used=["https://acme.com/"],
                    notes=["Collected homepage successfully."],
                    metadata={"documents_collected": 1},
                )
            ],
            completed_at=utc_now(),
        )

        state.merge_research_result(result)

        self.assertEqual(len(state.source_summaries), 1)
        summary = state.source_summaries[0]
        self.assertEqual(summary["source_name"], "website")
        self.assertEqual(summary["confidence"], "high")
        self.assertEqual(summary["documents_used"], ["https://acme.com/"])
        self.assertTrue(summary["key_findings"])
        self.assertTrue(summary["notable_gaps"])
        self.assertEqual(len(state.claims), 1)


if __name__ == "__main__":
    unittest.main()

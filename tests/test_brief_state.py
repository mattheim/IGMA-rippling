from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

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
from igma_agent.storage import SessionStore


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

    def test_store_update_brief_state_computes_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            result = ResearchToolResult(
                request=ResearchRequest(
                    competitor="Acme",
                    domain="acme.com",
                    research_goal="Understand Acme marketing",
                    focus_areas=["pricing", "public reaction"],
                    preferred_sources=["website", "social"],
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
                        summary="Website analysis found pricing claims.",
                        claims=[
                            Claim(
                                claim_text="Acme promotes transparent pricing for small businesses.",
                                claim_category="pricing",
                                source_url="https://acme.com/pricing",
                                page_type="pricing",
                                supporting_snippet="Transparent pricing for small businesses.",
                                confidence="high",
                                theme_tags=["pricing", "transparency", "smb"],
                            )
                        ],
                    ),
                    AnalyzedSourceResult(
                        source_name="social",
                        collection_status="success",
                        analyzed_at=utc_now(),
                        summary="Social analysis found public reaction claims.",
                        claims=[
                            Claim(
                                claim_text="Public discussion describes Acme as expensive for startups.",
                                claim_category="messaging",
                                source_url="https://reddit.com/r/saas/acme",
                                page_type="social-thread",
                                supporting_snippet="Acme feels expensive and confusing for startups.",
                                confidence="medium",
                                theme_tags=["public-reaction", "pricing-pushback", "confusion", "startups"],
                            )
                        ],
                    ),
                ],
                completed_at=utc_now(),
            )

            state = store.update_brief_state("session-test", result)

            self.assertIsNotNone(state.synthesis)
            assert state.synthesis is not None
            self.assertIn("contradictory signals", state.synthesis.summary)
            self.assertTrue(state.synthesis.contradictory_signals)
            self.assertTrue(state.synthesis.missing_signals)


if __name__ == "__main__":
    unittest.main()

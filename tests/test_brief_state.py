from __future__ import annotations

import json
import unittest
from pathlib import Path
import tempfile

from igma_agent.models import utc_now
from igma_agent.research.briefing import build_export_payload
from igma_agent.research.models import (
    AnalyzedSourceResult,
    BriefSynthesis,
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

    def test_build_export_payload_contains_auditable_sections(self) -> None:
        state = CompetitorBriefState(
            competitor="Acme",
            domain="acme.com",
            created_at=utc_now(),
            updated_at=utc_now(),
            latest_completed_at=utc_now(),
            research_goals=["Understand Acme positioning"],
            focus_areas=["positioning", "pricing"],
            source_summaries=[
                {
                    "source_name": "website",
                    "collection_status": "success",
                    "coverage_level": "limited",
                    "confidence": "medium",
                    "summary": "Website analysis found 2 claims.",
                    "key_findings": ["Acme frames itself as an all-in-one payroll and HR platform."],
                    "notable_gaps": ["Website coverage is thin and may miss product or pricing context."],
                    "documents_used": ["https://acme.com/"],
                    "notes": ["Collected homepage successfully."],
                    "claim_count": 1,
                }
            ],
            claims=[
                Claim(
                    claim_text="Acme frames itself as an all-in-one payroll and HR platform.",
                    claim_category="positioning",
                    source_url="https://acme.com/",
                    page_type="homepage",
                    supporting_snippet="All-in-one payroll and HR.",
                    confidence="high",
                    theme_tags=["all-in-one", "platform"],
                )
            ],
            notes=["Website coverage is limited: Only the homepage was collected."],
            synthesis=BriefSynthesis(
                synthesized_at=utc_now(),
                summary="Cross-source synthesis found 0 reinforcing signals, 0 contradictory signals, and 3 missing signals across 1 successful source(s).",
                missing_signals=["Press coverage is missing or incomplete."],
            ),
        )

        payload = build_export_payload(state)

        self.assertIn("sections", payload)
        self.assertIn("source_summaries", payload)
        self.assertIn("evidence_references", payload)
        self.assertIn("blocked_or_limited_sources", payload)
        self.assertIn("synthesis", payload)
        self.assertIn("relevance_to_rippling", payload["sections"])
        self.assertTrue(payload["sections"]["relevance_to_rippling"]["strategic_takeaways"])
        self.assertTrue(payload["sections"]["relevance_to_rippling"]["campaign_angles_to_exploit"])
        self.assertTrue(payload["blocked_or_limited_sources"])
        self.assertTrue(payload["limitations"])

    def test_export_brief_writes_structured_json_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session_id = "session-test"
            state = CompetitorBriefState(
                competitor="Acme",
                domain="acme.com",
                created_at=utc_now(),
                updated_at=utc_now(),
                latest_completed_at=utc_now(),
                source_summaries=[
                    {
                        "source_name": "website",
                        "collection_status": "success",
                        "coverage_level": "limited",
                        "confidence": "medium",
                        "summary": "Website analysis found 2 claims.",
                        "claim_count": 1,
                    }
                ],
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
                synthesis=BriefSynthesis(
                    synthesized_at=utc_now(),
                    summary="Cross-source synthesis found 0 reinforcing signals, 0 contradictory signals, and 3 missing signals across 1 successful source(s).",
                    missing_signals=["Press coverage is missing or incomplete."],
                ),
            )
            store.save_brief_state(session_id, state)

            json_path, markdown_path = store.export_brief(session_id)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")

            self.assertIn("sections", payload)
            self.assertIn("evidence_references", payload)
            self.assertIn("blocked_or_limited_sources", payload)
            self.assertIn("synthesis", payload)
            self.assertIn("## Relevance To Rippling", markdown)


if __name__ == "__main__":
    unittest.main()

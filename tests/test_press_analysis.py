from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from igma_agent.agent import ConversationalAgent
from igma_agent.models import SessionState, utc_now
from igma_agent.research.analyzers.press_analysis import analyze_press_source
from igma_agent.research.briefing import render_markdown_brief
from igma_agent.research.models import (
    BriefSynthesis,
    CollectedDocument,
    CompetitorBriefState,
    ResearchRequest,
    ResearchTarget,
    SourceResult,
)
from igma_agent.storage import SessionStore


class DummyClient:
    pass


class PressAnalysisTests(unittest.TestCase):
    def test_fallback_maps_launch_article_into_press_claim(self) -> None:
        source_result = SourceResult(
            source_name="press",
            status="success",
            collected_at=utc_now(),
            documents=[
                CollectedDocument(
                    url="https://acme.com/news/2026/06/acme-launches-global-payroll",
                    final_url="https://acme.com/news/2026/06/acme-launches-global-payroll",
                    title="Acme launches global payroll",
                    fetched_at=utc_now(),
                    page_type="news-article",
                    content_text="Acme launched a global payroll product for enterprise teams.",
                    metadata={"published_at": "2026-06-10T09:00:00Z"},
                )
            ],
        )

        analysis = analyze_press_source(
            target=ResearchTarget.from_competitor("acme.com"),
            source_result=source_result,
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"]),
            llm_service=None,
        )

        self.assertEqual(len(analysis.claims), 1)
        self.assertEqual(analysis.claims[0].claim_category, "launch")
        self.assertEqual(analysis.claims[0].source_date, "2026-06-10T09:00:00Z")
        self.assertEqual(analysis.confidence, "medium")
        self.assertTrue(analysis.key_findings)
        self.assertTrue(analysis.documents_used)
        self.assertIn("recent-change claims", analysis.summary)

    def test_brief_recent_changes_uses_press_claims(self) -> None:
        state = CompetitorBriefState(
            competitor="Acme",
            domain="acme.com",
            created_at=utc_now(),
            updated_at=utc_now(),
            latest_completed_at=utc_now(),
            claims=[
                analyze_press_source(
                    target=ResearchTarget.from_competitor("acme.com"),
                    source_result=SourceResult(
                        source_name="press",
                        status="success",
                        collected_at=utc_now(),
                        documents=[
                            CollectedDocument(
                                url="https://acme.com/updates/june-release",
                                final_url="https://acme.com/updates/june-release",
                                title="June Product Update",
                                fetched_at=utc_now(),
                                page_type="product-update",
                                content_text="We released new reporting workflows.",
                                metadata={"published_at": "2026-06-12T10:00:00Z"},
                            )
                        ],
                    ),
                    request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"]),
                    llm_service=None,
                ).claims[0]
            ],
        )

        brief = render_markdown_brief(state)

        self.assertIn("## Recent Changes", brief)
        self.assertIn("2026-06-12T10:00:00Z", brief)
        self.assertNotIn("did not yield article-backed change signals yet", brief)

    def test_brief_contains_synthesis_and_rippling_sections(self) -> None:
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
                    "coverage_level": "strong",
                    "confidence": "high",
                    "summary": "Website analysis found 3 claims.",
                }
            ],
        )
        state.claims = [
            analyze_press_source(
                target=ResearchTarget.from_competitor("acme.com"),
                source_result=SourceResult(
                    source_name="press",
                    status="success",
                    collected_at=utc_now(),
                    documents=[
                        CollectedDocument(
                            url="https://acme.com/updates/june-release",
                            final_url="https://acme.com/updates/june-release",
                            title="June Product Update",
                            fetched_at=utc_now(),
                            page_type="product-update",
                            content_text="We released new reporting workflows for SMB teams.",
                            metadata={"published_at": "2026-06-12T10:00:00Z"},
                        )
                    ],
                ),
                request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"]),
                llm_service=None,
            ).claims[0]
        ]
        state.synthesis = BriefSynthesis(
            synthesized_at=utc_now(),
            summary="Cross-source synthesis found 1 reinforcing signals, 0 contradictory signals, and 1 missing signals across 1 successful source(s).",
            reinforcing_signals=["Recent-change signals appear across press, website."],
            missing_signals=["Ads coverage is missing or incomplete."],
        )

        brief = render_markdown_brief(state)

        self.assertIn("## Cross-Source Synthesis", brief)
        self.assertIn("## Relevance To Rippling", brief)
        self.assertIn("Strategic takeaways:", brief)
        self.assertIn("Campaign angles to exploit:", brief)
        self.assertIn("## Evidence Register", brief)

    def test_recent_prompt_prefers_press_in_fallback_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            decision = agent._fallback_decision(session, "What changed recently at acme.com?", [])

            self.assertEqual(decision.action, "run_research")
            self.assertEqual(decision.preferred_sources, ["press", "website", "social"])


if __name__ == "__main__":
    unittest.main()

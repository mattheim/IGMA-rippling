from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from igma_agent.agent import ConversationalAgent
from igma_agent.models import SessionState, utc_now
from igma_agent.research.analyzers.social_analysis import analyze_social_source
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult
from igma_agent.storage import SessionStore


class DummyClient:
    pass


class SocialAnalysisTests(unittest.TestCase):
    def test_owned_social_video_maps_to_messaging_claim(self) -> None:
        source_result = SourceResult(
            source_name="social",
            status="success",
            collected_at=utc_now(),
            documents=[
                CollectedDocument(
                    url="https://www.youtube.com/watch?v=abc123",
                    final_url="https://www.youtube.com/watch?v=abc123",
                    title="How Acme automates payroll",
                    fetched_at=utc_now(),
                    page_type="social-video",
                    content_text="Automation for payroll and HR teams.",
                    metadata={
                        "platform": "youtube",
                        "signal_type": "owned_social",
                        "posted_at": "2026-06-20T10:00:00Z",
                    },
                )
            ],
        )

        analysis = analyze_social_source(
            target=ResearchTarget.from_competitor("acme.com"),
            source_result=source_result,
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["social"]),
            llm_service=None,
        )

        self.assertEqual(len(analysis.claims), 1)
        self.assertIn(analysis.claims[0].claim_category, {"messaging", "audience"})
        self.assertEqual(analysis.claims[0].source_date, "2026-06-20T10:00:00Z")
        self.assertEqual(analysis.confidence, "medium")
        self.assertTrue(analysis.key_findings)
        self.assertIn("youtube", analysis.claims[0].claim_text.lower())

    def test_public_reaction_maps_to_reaction_themes(self) -> None:
        source_result = SourceResult(
            source_name="social",
            status="success",
            collected_at=utc_now(),
            documents=[
                CollectedDocument(
                    url="https://www.reddit.com/r/SaaS/comments/abc/acme_feels_expensive/",
                    final_url="https://www.reddit.com/r/SaaS/comments/abc/acme_feels_expensive/",
                    title="Acme feels expensive for startups",
                    fetched_at=utc_now(),
                    page_type="social-thread",
                    content_text="We liked the demo but pricing felt expensive and confusing.",
                    metadata={
                        "platform": "reddit",
                        "signal_type": "public_reaction",
                        "posted_at": "2026-06-21T10:00:00Z",
                        "engagement_count": 24,
                    },
                )
            ],
        )

        analysis = analyze_social_source(
            target=ResearchTarget.from_competitor("acme.com"),
            source_result=source_result,
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["social"]),
            llm_service=None,
        )

        self.assertEqual(len(analysis.claims), 1)
        self.assertEqual(analysis.claims[0].claim_category, "messaging")
        self.assertIn("public-reaction", analysis.claims[0].theme_tags)
        self.assertTrue(any(tag in analysis.claims[0].theme_tags for tag in ("pricing-pushback", "confusion")))

    def test_social_prompt_prefers_social_source_in_fallback_decision(self) -> None:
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

            decision = agent._fallback_decision(session, "How are people reacting to Acme on Reddit?", [])

            self.assertEqual(decision.action, "run_research")
            self.assertEqual(decision.preferred_sources, ["social", "website"])


if __name__ == "__main__":
    unittest.main()

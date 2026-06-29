from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from igma_agent.agent import ConversationalAgent
from igma_agent.models import SessionState, utc_now
from igma_agent.research.analyzers.ads_analysis import analyze_ads_source
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult
from igma_agent.storage import SessionStore


class DummyClient:
    pass


class AdsAnalysisTests(unittest.TestCase):
    def test_paid_ad_creative_maps_to_message_or_pricing_claim(self) -> None:
        source_result = SourceResult(
            source_name="ads",
            status="success",
            collected_at=utc_now(),
            documents=[
                CollectedDocument(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    final_url="https://acme.com/payroll",
                    title="Run payroll in minutes",
                    fetched_at=utc_now(),
                    page_type="ad-creative",
                    content_text="Run payroll in minutes. Automated payroll and HR for small business teams. Get demo.",
                    metadata={
                        "platform": "google",
                        "creative_headline": "Run payroll in minutes",
                        "creative_description": "Automated payroll and HR for small business teams.",
                        "cta_text": "Get demo",
                        "landing_page": "https://acme.com/payroll",
                        "last_seen": "2026-06-20",
                        "theme_tags": ["google", "paid-ads", "demo-cta", "payroll", "smb"],
                    },
                )
            ],
        )

        analysis = analyze_ads_source(
            target=ResearchTarget.from_competitor("acme.com"),
            source_result=source_result,
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["ads"]),
            llm_service=None,
        )

        self.assertEqual(len(analysis.claims), 1)
        self.assertIn(analysis.claims[0].claim_category, {"messaging", "audience", "pricing"})
        self.assertEqual(analysis.confidence, "medium")
        self.assertTrue(analysis.key_findings)
        self.assertIn("paid creative", analysis.claims[0].claim_text)
        self.assertIn("demo-cta", analysis.claims[0].theme_tags)

    def test_ads_prompt_prefers_ads_source_in_fallback_decision(self) -> None:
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

            decision = agent._fallback_decision(session, "What paid ad messaging is Acme using right now?", [])

            self.assertEqual(decision.action, "run_research")
            self.assertEqual(decision.preferred_sources, ["ads"])


if __name__ == "__main__":
    unittest.main()

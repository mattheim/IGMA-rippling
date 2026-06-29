from __future__ import annotations

import unittest

from igma_agent.models import utc_now
from igma_agent.research.models import Claim, CompetitorBriefState
from igma_agent.research.synthesis import synthesize_brief_state


class SynthesisTests(unittest.TestCase):
    def test_synthesis_detects_reinforcing_and_contradictory_signals(self) -> None:
        state = CompetitorBriefState(
            competitor="Acme",
            domain="acme.com",
            created_at=utc_now(),
            updated_at=utc_now(),
            source_summaries=[
                {"source_name": "website", "collection_status": "success"},
                {"source_name": "social", "collection_status": "success"},
                {"source_name": "ads", "collection_status": "success"},
            ],
            claims=[
                Claim(
                    claim_text="Acme promotes transparent pricing for SMB teams.",
                    claim_category="pricing",
                    source_url="https://acme.com/pricing",
                    page_type="pricing",
                    supporting_snippet="Transparent pricing for SMB teams.",
                    confidence="high",
                    theme_tags=["pricing", "transparency", "smb"],
                ),
                Claim(
                    claim_text="Acme uses paid creative to target SMB teams.",
                    claim_category="audience",
                    source_url="https://acme.com/payroll",
                    page_type="ad-creative",
                    supporting_snippet="Payroll for SMB teams.",
                    confidence="medium",
                    theme_tags=["smb", "paid-ads"],
                ),
                Claim(
                    claim_text="Public discussion says Acme feels expensive and confusing.",
                    claim_category="messaging",
                    source_url="https://reddit.com/r/saas/acme",
                    page_type="social-thread",
                    supporting_snippet="Feels expensive and confusing.",
                    confidence="medium",
                    theme_tags=["public-reaction", "pricing-pushback", "confusion"],
                ),
            ],
        )

        synthesis = synthesize_brief_state(state)

        self.assertTrue(synthesis.reinforcing_signals)
        self.assertTrue(synthesis.contradictory_signals)
        self.assertTrue(any("pricing" in signal.lower() for signal in synthesis.contradictory_signals))
        self.assertTrue(any("smb" in signal.lower() for signal in synthesis.reinforcing_signals))


if __name__ == "__main__":
    unittest.main()

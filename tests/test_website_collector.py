from __future__ import annotations

import unittest

from igma_agent.research.collectors.website import WebsiteCollector
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget


class WebsiteCollectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = WebsiteCollector()
        self.target = ResearchTarget.from_competitor("acme.com")

    def test_select_candidate_urls_prefers_same_domain_ranked_links(self) -> None:
        discovered_urls = [
            "https://acme.com/pricing",
            "https://acme.com/product/payroll",
            "https://acme.com/blog/company-update",
            "https://external.example/pricing",
            "https://acme.com/pricing#plans",
            "https://acme.com/solutions/hr",
        ]
        request = ResearchRequest(
            competitor="Acme",
            domain="acme.com",
            focus_areas=["pricing"],
            questions_to_answer=["What pricing language and offers are emphasized?"],
            depth="quick",
        )

        selected = self.collector._select_candidate_urls(
            self.target,
            discovered_urls,
            request=request,
            page_limit=3,
        )

        self.assertEqual(
            selected,
            [
                "https://acme.com/product/payroll",
                "https://acme.com/pricing",
            ],
        )

    def test_normalize_links_dedupes_and_strips_fragments(self) -> None:
        normalized = self.collector._normalize_links(
            "https://acme.com",
            [
                "/pricing#plans",
                "https://acme.com/pricing",
                "mailto:press@acme.com",
                "javascript:void(0)",
                "https://acme.com/product/payroll#overview",
            ],
        )

        self.assertEqual(
            normalized,
            [
                "https://acme.com/pricing",
                "https://acme.com/product/payroll",
            ],
        )

    def test_guess_page_type_classifies_core_marketing_pages(self) -> None:
        self.assertEqual(
            self.collector._guess_page_type("https://acme.com/", "Acme"),
            "homepage",
        )
        self.assertEqual(
            self.collector._guess_page_type("https://acme.com/pricing", "Pricing"),
            "pricing",
        )
        self.assertEqual(
            self.collector._guess_page_type("https://acme.com/product/payroll", "Payroll Product"),
            "product",
        )
        self.assertEqual(
            self.collector._guess_page_type("https://acme.com/customers/case-study", "Customer Story"),
            "customer-story",
        )

    def test_page_limit_changes_with_depth(self) -> None:
        self.assertEqual(self.collector._page_limit(None), 5)
        self.assertEqual(self.collector._page_limit(ResearchRequest(competitor="Acme", depth="quick")), 3)
        self.assertEqual(self.collector._page_limit(ResearchRequest(competitor="Acme", depth="deep")), 7)

    def test_assess_coverage_marks_homepage_only_as_limited(self) -> None:
        coverage_level, reason = self.collector._assess_coverage(
            [
                CollectedDocument(
                    url="https://acme.com/",
                    final_url="https://acme.com/",
                    title="Acme",
                    fetched_at="2026-06-29T00:00:00Z",
                    page_type="homepage",
                    content_text="Acme homepage",
                )
            ],
            request=ResearchRequest(competitor="Acme", domain="acme.com", focus_areas=["positioning"]),
        )

        self.assertEqual(coverage_level, "limited")
        self.assertIn("Only the homepage", reason)

    def test_assess_coverage_marks_homepage_plus_pricing_as_strong(self) -> None:
        coverage_level, reason = self.collector._assess_coverage(
            [
                CollectedDocument(
                    url="https://acme.com/",
                    final_url="https://acme.com/",
                    title="Acme",
                    fetched_at="2026-06-29T00:00:00Z",
                    page_type="homepage",
                    content_text="Acme homepage",
                ),
                CollectedDocument(
                    url="https://acme.com/pricing",
                    final_url="https://acme.com/pricing",
                    title="Pricing",
                    fetched_at="2026-06-29T00:00:00Z",
                    page_type="pricing",
                    content_text="Acme pricing",
                ),
            ],
            request=ResearchRequest(competitor="Acme", domain="acme.com", focus_areas=["pricing"]),
        )

        self.assertEqual(coverage_level, "strong")
        self.assertIn("supported by product, pricing", reason)


if __name__ == "__main__":
    unittest.main()

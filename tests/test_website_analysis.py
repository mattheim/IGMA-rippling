from __future__ import annotations

import unittest

from igma_agent.research.analyzers.web_analysis import analyze_website_documents, analyze_website_source
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult


class FailingLLMService:
    def generate_structured(self, **_: object) -> object:
        raise RuntimeError("structured extraction unavailable")


class WebsiteAnalysisTests(unittest.TestCase):
    def test_analyze_website_documents_returns_note_when_empty(self) -> None:
        result = analyze_website_documents("Acme", [])

        self.assertEqual(result.claims, [])
        self.assertIn("No website documents were provided", result.notes[0])

    def test_fallback_analysis_creates_claims_and_preserves_source_date(self) -> None:
        documents = [
            CollectedDocument(
                url="https://acme.com/pricing",
                final_url="https://acme.com/pricing",
                title="Acme Pricing",
                fetched_at="2026-06-28T00:00:00Z",
                page_type="pricing",
                content_text=(
                    "Simple, transparent pricing for small business payroll. "
                    "Automated payroll and compliance in one platform."
                ),
                metadata={"published_at": "2026-06-15T09:00:00Z"},
            )
        ]

        result = analyze_website_documents("Acme", documents, llm_service=None)

        self.assertEqual(len(result.claims), 2)
        self.assertEqual(result.claims[0].claim_category, "pricing")
        self.assertEqual(result.claims[0].source_date, "2026-06-15T09:00:00Z")
        self.assertIn("Acme Pricing", result.claims[0].claim_text)
        self.assertEqual(result.claims[1].claim_category, "pricing")
        self.assertIn("pricing", result.claims[1].theme_tags)
        self.assertIn("transparency", result.claims[1].theme_tags)

    def test_llm_failure_falls_back_to_deterministic_analysis(self) -> None:
        documents = [
            CollectedDocument(
                url="https://acme.com/product/hr",
                final_url="https://acme.com/product/hr",
                title="Acme HR Platform",
                fetched_at="2026-06-28T00:00:00Z",
                page_type="product",
                content_text="A simple all-in-one HR platform for startups.",
            )
        ]

        result = analyze_website_documents("Acme", documents, llm_service=FailingLLMService())  # type: ignore[arg-type]

        self.assertGreaterEqual(len(result.claims), 1)
        self.assertTrue(
            any("Structured LLM extraction failed" in note for note in result.notes)
        )

    def test_analyze_website_source_wraps_claims_notes_and_metadata(self) -> None:
        source_result = SourceResult(
            source_name="website",
            status="success",
            collected_at="2026-06-28T00:00:00Z",
            documents=[
                CollectedDocument(
                    url="https://acme.com/",
                    final_url="https://acme.com/",
                    title="Acme | Payroll and HR",
                    fetched_at="2026-06-28T00:00:00Z",
                    page_type="homepage",
                    content_text="Payroll, HR, and benefits for growing companies.",
                )
            ],
            notes=["Collected homepage successfully."],
        )

        analysis = analyze_website_source(
            target=ResearchTarget.from_competitor("acme.com"),
            source_result=source_result,
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["website"]),
            llm_service=None,
        )

        self.assertEqual(analysis.source_name, "website")
        self.assertEqual(analysis.collection_status, "success")
        self.assertEqual(analysis.metadata["documents_collected"], 1)
        self.assertEqual(analysis.confidence, "medium")
        self.assertTrue(analysis.key_findings)
        self.assertTrue(analysis.documents_used)
        self.assertTrue(analysis.notable_gaps)
        self.assertIn("Collected homepage successfully.", analysis.notes)
        self.assertIn("Website analysis found", analysis.summary)


if __name__ == "__main__":
    unittest.main()

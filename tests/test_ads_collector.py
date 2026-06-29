from __future__ import annotations

import unittest
from urllib.error import HTTPError, URLError

from igma_agent.research.collectors.ads import AdsLibraryCollector, FetchResult
from igma_agent.research.models import ResearchRequest, ResearchTarget


class FakeAdsCollector(AdsLibraryCollector):
    def __init__(self, responses: dict[str, FetchResult | Exception]) -> None:
        self._responses = responses

    def _fetch_url(self, url: str) -> FetchResult:  # type: ignore[override]
        response = self._responses.get(url)
        if response is None:
            raise URLError(f"no fixture for {url}")
        if isinstance(response, Exception):
            raise response
        return response


class AdsCollectorTests(unittest.TestCase):
    def test_collects_public_google_ad_cards_without_login(self) -> None:
        collector = FakeAdsCollector(
            {
                "https://adstransparency.google.com/?region=US&searchTerm=acme.com": FetchResult(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    final_url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    content_type="text/html",
                    text="""
                    <html><head><title>Google Ads</title></head><body>
                      <article data-ad-card data-format="image" data-first-seen="2026-06-01" data-last-seen="2026-06-20">
                        <h2 data-headline>Run payroll in minutes</h2>
                        <p data-body>Automated payroll and HR for small business teams.</p>
                        <span data-cta>Get demo</span>
                        <a href="https://acme.com/payroll">View</a>
                      </article>
                    </body></html>
                    """,
                )
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["ads"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.documents), 1)
        self.assertEqual(result.documents[0].page_type, "ad-creative")
        self.assertEqual(result.documents[0].metadata["platform"], "google")
        self.assertEqual(result.documents[0].metadata["cta_text"], "Get demo")
        self.assertFalse(result.documents[0].metadata["login_required"])

    def test_falls_back_when_meta_is_blocked_but_google_succeeds(self) -> None:
        collector = FakeAdsCollector(
            {
                "https://adstransparency.google.com/?region=US&searchTerm=acme.com": HTTPError(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    code=403,
                    msg="Forbidden",
                    hdrs=None,
                    fp=None,
                ),
                "https://adstransparency.google.com/?region=US&searchTerm=acme": HTTPError(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme",
                    code=403,
                    msg="Forbidden",
                    hdrs=None,
                    fp=None,
                ),
                "https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com": FetchResult(
                    url="https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com",
                    final_url="https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com",
                    content_type="text/html",
                    text="""
                    <html><head><title>Meta Ad Library</title></head><body>
                      Sponsored Learn more Unified HR, IT, and payroll for modern teams. Start free today.
                    </body></html>
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["ads"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertTrue(any("blocked" in note.lower() for note in result.notes))
        self.assertEqual(result.documents[0].metadata["platform"], "meta")

    def test_returns_empty_when_public_ad_surfaces_are_not_parseable(self) -> None:
        collector = FakeAdsCollector(
            {
                "https://adstransparency.google.com/?region=US&searchTerm=acme.com": FetchResult(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    final_url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    content_type="text/html",
                    text="<html><body></body></html>",
                ),
                "https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com": FetchResult(
                    url="https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com",
                    final_url="https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL&media_type=all&search_type=keyword_unordered&q=acme.com",
                    content_type="text/html",
                    text="<html><body></body></html>",
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["ads"], depth="quick"),
        )

        self.assertEqual(result.status, "empty")
        self.assertTrue(any("No public paid-ad documents were collected" in note for note in result.notes))

    def test_marks_search_shell_only_results_as_limited(self) -> None:
        collector = FakeAdsCollector(
            {
                "https://adstransparency.google.com/?region=US&searchTerm=acme.com": FetchResult(
                    url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    final_url="https://adstransparency.google.com/?region=US&searchTerm=acme.com",
                    content_type="text/html",
                    text="""
                    <html><head><title>Google Ads</title></head><body>
                      Sponsored results for Acme payroll software. Learn more about payroll and HR tools.
                    </body></html>
                    """,
                )
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["ads"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.metadata["coverage_level"], "limited")
        self.assertEqual(result.documents[0].metadata["collection_method"], "heuristic_text_shell")
        self.assertTrue(any("Ads coverage is limited" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()

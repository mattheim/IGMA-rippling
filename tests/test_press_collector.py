from __future__ import annotations

import unittest
from urllib.error import URLError

from igma_agent.research.collectors.press import FetchResult, PressCollector
from igma_agent.research.models import ResearchRequest, ResearchTarget


class FakePressCollector(PressCollector):
    def __init__(self, responses: dict[str, FetchResult]) -> None:
        self._responses = responses

    def _fetch_url(self, url: str) -> FetchResult:  # type: ignore[override]
        response = self._responses.get(url)
        if response is None:
            raise URLError(f"no fixture for {url}")
        return response


class PressCollectorTests(unittest.TestCase):
    def test_collects_newsroom_surface_and_article(self) -> None:
        collector = FakePressCollector(
            {
                "https://acme.com/newsroom": FetchResult(
                    url="https://acme.com/newsroom",
                    final_url="https://acme.com/newsroom",
                    content_type="text/html",
                    text="""
                    <html><head><title>Acme Newsroom</title></head>
                    <body>
                      <a href="/news/2026/06/acme-launches-global-payroll">Launch</a>
                      <a href="https://external.example/story">Ignore me</a>
                    </body></html>
                    """,
                ),
                "https://acme.com/news/2026/06/acme-launches-global-payroll": FetchResult(
                    url="https://acme.com/news/2026/06/acme-launches-global-payroll",
                    final_url="https://acme.com/news/2026/06/acme-launches-global-payroll",
                    content_type="text/html",
                    text="""
                    <html><head>
                      <title>Acme launches global payroll</title>
                      <meta property="article:published_time" content="2026-06-10T09:00:00Z" />
                    </head>
                    <body><article>Acme launched a new global payroll product for enterprise teams.</article></body></html>
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.documents[0].page_type, "press-index")
        self.assertEqual(result.documents[1].page_type, "news-article")
        self.assertEqual(result.documents[1].metadata["published_at"], "2026-06-10T09:00:00Z")
        self.assertEqual(result.documents[1].metadata["source_section"], "news")
        self.assertEqual(result.documents[1].metadata["discovery_method"], "known_path")
        self.assertNotIn("external.example", " ".join(result.documents[0].discovered_urls))

    def test_collects_article_from_feed_when_surface_is_missing(self) -> None:
        collector = FakePressCollector(
            {
                "https://acme.com/feed": FetchResult(
                    url="https://acme.com/feed",
                    final_url="https://acme.com/feed",
                    content_type="application/rss+xml",
                    text="""
                    <rss><channel>
                      <item>
                        <title>Acme Product Update</title>
                        <link>https://acme.com/blog/2026/06/product-update</link>
                        <pubDate>2026-06-12T10:00:00Z</pubDate>
                      </item>
                    </channel></rss>
                    """,
                ),
                "https://acme.com/blog/2026/06/product-update": FetchResult(
                    url="https://acme.com/blog/2026/06/product-update",
                    final_url="https://acme.com/blog/2026/06/product-update",
                    content_type="text/html",
                    text="""
                    <html><head><title>June Product Update</title></head>
                    <body><article>We released new reporting workflows.</article></body></html>
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertTrue(any(document.metadata["discovery_method"] == "feed" for document in result.documents))
        self.assertTrue(any(document.page_type == "product-update" for document in result.documents))

    def test_returns_empty_with_clear_note_when_no_surfaces_exist(self) -> None:
        collector = FakePressCollector({})

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"], depth="quick"),
        )

        self.assertEqual(result.status, "empty")
        self.assertTrue(
            any("No first-party press/news surfaces were discovered" in note for note in result.notes)
        )

    def test_marks_press_without_timestamp_as_limited(self) -> None:
        collector = FakePressCollector(
            {
                "https://acme.com/newsroom": FetchResult(
                    url="https://acme.com/newsroom",
                    final_url="https://acme.com/newsroom",
                    content_type="text/html",
                    text="""
                    <html><head><title>Acme Newsroom</title></head>
                    <body><a href="/news/acme-update">Update</a></body></html>
                    """,
                ),
                "https://acme.com/news/acme-update": FetchResult(
                    url="https://acme.com/news/acme-update",
                    final_url="https://acme.com/news/acme-update",
                    content_type="text/html",
                    text="""
                    <html><head><title>Acme Update</title></head>
                    <body><article>Acme updated its onboarding workflow.</article></body></html>
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["press"], depth="quick"),
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.metadata["coverage_level"], "limited")
        self.assertTrue(any("Press coverage is limited" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()

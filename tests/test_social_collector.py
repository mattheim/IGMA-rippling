from __future__ import annotations

import unittest
from urllib.error import URLError

from igma_agent.research.collectors.social import FetchResult, SocialCollector
from igma_agent.research.models import ResearchRequest, ResearchTarget


class FakeSocialCollector(SocialCollector):
    def __init__(self, responses: dict[str, FetchResult]) -> None:
        self._responses = responses

    def _fetch_url(self, url: str) -> FetchResult:  # type: ignore[override]
        response = self._responses.get(url)
        if response is None:
            raise URLError(f"no fixture for {url}")
        return response


class SocialCollectorTests(unittest.TestCase):
    def test_collects_youtube_owned_social_and_reddit_reaction(self) -> None:
        collector = FakeSocialCollector(
            {
                "https://acme.com": FetchResult(
                    url="https://acme.com",
                    final_url="https://acme.com",
                    content_type="text/html",
                    text="""
                    <html><head><title>Acme</title></head>
                    <body>
                      <a href="https://www.youtube.com/@AcmeOfficial">YouTube</a>
                      <a href="/webinars/customer-automation">Webinar</a>
                    </body></html>
                    """,
                ),
                "https://www.youtube.com/@AcmeOfficial": FetchResult(
                    url="https://www.youtube.com/@AcmeOfficial",
                    final_url="https://www.youtube.com/@AcmeOfficial",
                    content_type="text/html",
                    text="""
                    <html><head><title>Acme YouTube</title></head>
                    <body>"channelId":"UC12345"</body></html>
                    """,
                ),
                "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345": FetchResult(
                    url="https://www.youtube.com/feeds/videos.xml?channel_id=UC12345",
                    final_url="https://www.youtube.com/feeds/videos.xml?channel_id=UC12345",
                    content_type="application/xml",
                    text="""
                    <feed xmlns="http://www.w3.org/2005/Atom">
                      <entry>
                        <title>How Acme automates payroll</title>
                        <link href="https://www.youtube.com/watch?v=abc123" />
                        <published>2026-06-20T10:00:00Z</published>
                        <author><name>Acme</name></author>
                      </entry>
                    </feed>
                    """,
                ),
                "https://acme.com/webinars/customer-automation": FetchResult(
                    url="https://acme.com/webinars/customer-automation",
                    final_url="https://acme.com/webinars/customer-automation",
                    content_type="text/html",
                    text="""
                    <html><head><title>Customer Automation Webinar</title></head>
                    <body>Join our webinar for modern HR leaders.</body></html>
                    """,
                ),
                "https://www.reddit.com/search.json?q=acme.com&sort=new&limit=2": FetchResult(
                    url="https://www.reddit.com/search.json?q=acme.com&sort=new&limit=2",
                    final_url="https://www.reddit.com/search.json?q=acme.com&sort=new&limit=2",
                    content_type="application/json",
                    text="""
                    {
                      "data": {
                        "children": [
                          {
                            "data": {
                              "title": "Acme feels expensive for startups",
                              "selftext": "We liked the demo but pricing felt high.",
                              "permalink": "/r/SaaS/comments/abc/acme_feels_expensive/",
                              "created_utc": 1781950000,
                              "author": "buyer1",
                              "subreddit": "SaaS",
                              "score": 15,
                              "num_comments": 8
                            }
                          }
                        ]
                      }
                    }
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["social"], depth="standard"),
        )

        self.assertEqual(result.status, "success")
        self.assertTrue(any(document.page_type == "social-profile" for document in result.documents))
        self.assertTrue(any(document.page_type == "social-video" for document in result.documents))
        self.assertTrue(any(document.page_type == "event-page" for document in result.documents))
        self.assertTrue(any(document.page_type == "social-thread" for document in result.documents))
        self.assertTrue(any(document.metadata.get("signal_type") == "owned_social" for document in result.documents))
        self.assertTrue(any(document.metadata.get("signal_type") == "public_reaction" for document in result.documents))

    def test_returns_empty_when_no_public_social_sources_are_found(self) -> None:
        collector = FakeSocialCollector(
            {
                "https://acme.com": FetchResult(
                    url="https://acme.com",
                    final_url="https://acme.com",
                    content_type="text/html",
                    text="<html><head><title>Acme</title></head><body>No social links here.</body></html>",
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["social"], depth="quick"),
        )

        self.assertEqual(result.status, "empty")
        self.assertTrue(any("No public social or public-reaction sources were collected" in note for note in result.notes))

    def test_marks_public_reaction_only_as_limited(self) -> None:
        collector = FakeSocialCollector(
            {
                "https://acme.com": FetchResult(
                    url="https://acme.com",
                    final_url="https://acme.com",
                    content_type="text/html",
                    text="<html><head><title>Acme</title></head><body>No owned social links here.</body></html>",
                ),
                "https://www.reddit.com/search.json?q=acme.com&sort=new&limit=5": FetchResult(
                    url="https://www.reddit.com/search.json?q=acme.com&sort=new&limit=5",
                    final_url="https://www.reddit.com/search.json?q=acme.com&sort=new&limit=5",
                    content_type="application/json",
                    text="""
                    {
                      "data": {
                        "children": [
                          {
                            "data": {
                              "title": "Acme feels expensive",
                              "selftext": "Pricing feels high.",
                              "permalink": "/r/SaaS/comments/abc/acme_feels_expensive/",
                              "created_utc": 1781950000,
                              "author": "buyer1",
                              "subreddit": "SaaS",
                              "score": 15,
                              "num_comments": 8
                            }
                          }
                        ]
                      }
                    }
                    """,
                ),
            }
        )

        result = collector.collect(
            target=ResearchTarget.from_competitor("acme.com"),
            request=ResearchRequest(competitor="Acme", domain="acme.com", preferred_sources=["social"], depth="standard"),
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.metadata["coverage_level"], "limited")
        self.assertTrue(any("Social coverage is limited" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()

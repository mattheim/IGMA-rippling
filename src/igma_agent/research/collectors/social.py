from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus, urljoin, urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult

USER_AGENT = "IGMAResearchBot/0.1 (+public marketing analysis)"
REQUEST_TIMEOUT_SECONDS = 15
MAX_EVENT_PAGES = 3
KNOWN_EVENT_PATHS = (
    "/events",
    "/webinars",
    "/resources/webinars",
    "/podcast",
)
EVENT_KEYWORDS = ("event", "events", "webinar", "conference", "summit", "podcast")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
REDDIT_SEARCH_URL = "https://www.reddit.com/search.json?q={query}&sort=new&limit={limit}"


@dataclass
class FetchResult:
    url: str
    final_url: str
    content_type: str
    text: str


@dataclass
class HTMLDocument:
    title: str = ""
    text: str = ""
    links: list[str] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)
    canonical_url: str | None = None
    time_values: list[str] = field(default_factory=list)


class _SimpleHTMLParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._inside_title = False
        self._skip_depth = 0
        self._text_parts: list[str] = []
        self._title_parts: list[str] = []
        self.links: list[str] = []
        self.meta: dict[str, str] = {}
        self.canonical_url: str | None = None
        self.time_values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key.lower(): (value or "") for key, value in attrs}
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
            return
        if tag == "title":
            self._inside_title = True
        if tag == "a":
            href = attr_map.get("href", "").strip()
            if href:
                self.links.append(urljoin(self._base_url, href))
        if tag == "meta":
            key = attr_map.get("property") or attr_map.get("name")
            content = attr_map.get("content", "").strip()
            if key and content:
                self.meta[key.lower()] = content
        if tag == "link":
            href = attr_map.get("href", "").strip()
            rel = set(attr_map.get("rel", "").lower().split())
            if "canonical" in rel and href:
                self.canonical_url = urljoin(self._base_url, href)
        if tag == "time":
            datetime_value = attr_map.get("datetime", "").strip()
            if datetime_value:
                self.time_values.append(datetime_value)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._inside_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        if self._inside_title:
            self._title_parts.append(text)
        self._text_parts.append(text)

    def to_document(self) -> HTMLDocument:
        return HTMLDocument(
            title=" ".join(self._title_parts).strip(),
            text=" ".join(self._text_parts).strip(),
            links=_dedupe(self.links),
            meta=self.meta,
            canonical_url=self.canonical_url,
            time_values=_dedupe(self.time_values),
        )


class SocialCollector(SourceCollector):
    source_name = "social"

    def collect(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None = None,
    ) -> SourceResult:
        collected_at = utc_now()
        if not target.domain or not target.homepage_url:
            return SourceResult(
                source_name=self.source_name,
                status="unavailable",
                collected_at=collected_at,
                notes=["Social collection needs a competitor domain such as `gusto.com`."],
                metadata={"target_competitor": target.competitor},
            )

        try:
            return self._collect_public_social(target, request=request, collected_at=collected_at)
        except HTTPError as exc:
            status = "blocked" if exc.code in {401, 403} else "error"
            return SourceResult(
                source_name=self.source_name,
                status=status,
                collected_at=collected_at,
                notes=[f"Failed to collect social/public-reaction data: {self._compact_error(exc)}"],
                metadata={"target_domain": target.domain},
            )
        except (URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            return SourceResult(
                source_name=self.source_name,
                status="error",
                collected_at=collected_at,
                notes=[f"Failed to collect social/public-reaction data: {self._compact_error(exc)}"],
                metadata={"target_domain": target.domain},
            )

    def _collect_public_social(
        self,
        target: ResearchTarget,
        *,
        request: ResearchRequest | None,
        collected_at: str,
    ) -> SourceResult:
        notes: list[str] = []
        documents: list[CollectedDocument] = []
        page_limit = self._page_limit(request)
        homepage_links: list[str] = []

        try:
            homepage = self._fetch_url(target.homepage_url)
            if self._is_html(homepage):
                homepage_doc = self._parse_html_document(homepage.final_url, homepage.text)
                homepage_links = homepage_doc.links
        except Exception as exc:
            notes.append(f"Homepage social discovery was limited: {self._compact_error(exc)}")

        youtube_links = self._discover_youtube_links(homepage_links)
        event_links = self._discover_event_links(target, homepage_links)

        if youtube_links:
            documents.extend(self._collect_youtube_documents(youtube_links[0], page_limit=page_limit, notes=notes))
        else:
            notes.append("No official YouTube link was discovered from the competitor website.")

        for event_link in event_links[:MAX_EVENT_PAGES]:
            if len(documents) >= page_limit:
                break
            document = self._collect_event_page(event_link, target, notes)
            if document is not None:
                documents.append(document)

        reaction_budget = max(page_limit - len(documents), 1)
        documents.extend(
            self._collect_reddit_documents(
                target,
                request=request,
                limit=reaction_budget,
                notes=notes,
            )
        )

        status = "success" if documents else "empty"
        if status == "empty":
            notes.append("No public social or public-reaction sources were collected.")
        coverage_level, coverage_reason = self._assess_coverage(documents)
        if status == "success" and coverage_level == "limited":
            notes.append(f"Social coverage is limited: {coverage_reason}")

        return SourceResult(
            source_name=self.source_name,
            status=status,
            collected_at=collected_at,
            documents=documents[:page_limit],
            notes=notes,
            metadata={
                "target_domain": target.domain,
                "documents_collected": min(len(documents), page_limit),
                "coverage_level": coverage_level,
                "coverage_reason": coverage_reason,
            },
        )

    def _collect_youtube_documents(
        self,
        youtube_url: str,
        *,
        page_limit: int,
        notes: list[str],
    ) -> list[CollectedDocument]:
        try:
            result = self._fetch_url(youtube_url)
        except Exception as exc:
            notes.append(f"YouTube collection skipped: {self._compact_error(exc)}")
            return []

        if not self._is_html(result):
            return []

        html_doc = self._parse_html_document(result.final_url, result.text)
        documents = [
            CollectedDocument(
                url=youtube_url,
                final_url=result.final_url,
                title=html_doc.title or result.final_url,
                fetched_at=utc_now(),
                page_type="social-profile",
                content_text=self._clean_text(html_doc.text),
                discovered_urls=_dedupe(html_doc.links),
                metadata={
                    "platform": "youtube",
                    "signal_type": "owned_social",
                    "profile_url": result.final_url,
                    "author_type": "competitor",
                    "post_type": "channel",
                    "discovery_method": "website_link",
                    "canonical_url": html_doc.canonical_url or result.final_url,
                    "posted_at": self._extract_published_at(html_doc),
                },
            )
        ]

        channel_id = self._extract_youtube_channel_id(result.text)
        if channel_id is None:
            notes.append("YouTube channel feed was not discoverable from the public channel page.")
            return documents[:page_limit]

        feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
        try:
            feed_result = self._fetch_url(feed_url)
            documents.extend(self._collect_youtube_feed_entries(feed_result.text, limit=max(page_limit - 1, 0)))
        except Exception as exc:
            notes.append(f"YouTube feed collection skipped: {self._compact_error(exc)}")

        return documents[:page_limit]

    def _collect_youtube_feed_entries(self, feed_text: str, *, limit: int) -> list[CollectedDocument]:
        if limit <= 0:
            return []

        root = ET.fromstring(feed_text)
        documents: list[CollectedDocument] = []
        for entry in root.iter():
            if _local_name(entry.tag) != "entry":
                continue
            title = self._find_entry_text(entry, {"title"}) or "YouTube video"
            published_at = self._find_entry_text(entry, {"published"})
            url = self._find_feed_link(entry) or ""
            author = self._find_entry_text(entry, {"name"})
            description = self._find_entry_text(entry, {"description", "group"})
            if not url:
                continue
            documents.append(
                CollectedDocument(
                    url=url,
                    final_url=url,
                    title=title,
                    fetched_at=utc_now(),
                    page_type="social-video",
                    content_text=self._clean_text(description or title),
                    metadata={
                        "platform": "youtube",
                        "signal_type": "owned_social",
                        "profile_url": "",
                        "posted_at": published_at,
                        "author_name": author,
                        "author_type": "competitor",
                        "post_type": "video",
                        "discovery_method": "youtube_feed",
                    },
                )
            )
            if len(documents) >= limit:
                break
        return documents

    def _assess_coverage(self, documents: list[CollectedDocument]) -> tuple[str, str]:
        if not documents:
            return "none", "No social or public-reaction documents were collected."

        owned_documents = [
            document
            for document in documents
            if document.metadata.get("signal_type") == "owned_social"
        ]
        high_signal_owned = [
            document
            for document in owned_documents
            if document.page_type in {"social-video", "event-page"}
        ]
        reaction_documents = [
            document
            for document in documents
            if document.metadata.get("signal_type") == "public_reaction"
        ]

        if high_signal_owned:
            return "strong", "Owned social content was collected from a public competitor channel."
        if owned_documents:
            return "limited", "Only profile-level owned social coverage was collected."
        if reaction_documents:
            return "limited", "Only public-reaction coverage was collected without competitor-owned channel evidence."
        return "limited", "Social documents were collected, but they are weak for owned-channel analysis."

    def _collect_event_page(
        self,
        url: str,
        target: ResearchTarget,
        notes: list[str],
    ) -> CollectedDocument | None:
        try:
            result = self._fetch_url(url)
        except Exception as exc:
            notes.append(f"Event page skipped {url}: {self._compact_error(exc)}")
            return None

        if not self._is_html(result) or not self._is_same_domain(result.final_url, target.domain):
            return None

        html_doc = self._parse_html_document(result.final_url, result.text)
        return CollectedDocument(
            url=url,
            final_url=result.final_url,
            title=html_doc.title or result.final_url,
            fetched_at=utc_now(),
            page_type="event-page",
            content_text=self._clean_text(html_doc.text),
            discovered_urls=[link for link in html_doc.links if self._is_same_domain(link, target.domain)],
            metadata={
                "platform": "website",
                "signal_type": "owned_social",
                "posted_at": self._extract_published_at(html_doc),
                "author_type": "competitor",
                "post_type": "event_page",
                "source_section": self._infer_event_section(result.final_url),
                "discovery_method": "website_link",
            },
        )

    def _collect_reddit_documents(
        self,
        target: ResearchTarget,
        *,
        request: ResearchRequest | None,
        limit: int,
        notes: list[str],
    ) -> list[CollectedDocument]:
        if limit <= 0:
            return []

        search_terms = self._reddit_search_terms(target, request=request)
        seen_urls: set[str] = set()
        documents: list[CollectedDocument] = []
        for term in search_terms:
            search_url = REDDIT_SEARCH_URL.format(query=quote_plus(term), limit=limit)
            try:
                payload = json.loads(self._fetch_url(search_url).text)
            except Exception as exc:
                notes.append(f"Reddit search skipped for '{term}': {self._compact_error(exc)}")
                continue

            for child in payload.get("data", {}).get("children", []):
                data = child.get("data", {})
                permalink = data.get("permalink")
                if not permalink:
                    continue
                url = urljoin("https://www.reddit.com", permalink)
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                title = data.get("title", "Reddit discussion")
                body = " ".join(part for part in (title, data.get("selftext", "")) if part).strip()
                documents.append(
                    CollectedDocument(
                        url=url,
                        final_url=url,
                        title=title,
                        fetched_at=utc_now(),
                        page_type="social-thread",
                        content_text=self._clean_text(body),
                        metadata={
                            "platform": "reddit",
                            "signal_type": "public_reaction",
                            "posted_at": self._format_reddit_timestamp(data.get("created_utc")),
                            "author_name": data.get("author"),
                            "author_type": "public",
                            "post_type": "thread",
                            "engagement_visible": True,
                            "engagement_count": data.get("score", 0) + data.get("num_comments", 0),
                            "reaction_theme": "discussion",
                            "source_section": data.get("subreddit"),
                            "discovery_method": "reddit_search",
                        },
                    )
                )
                if len(documents) >= limit:
                    return documents
        return documents

    def _fetch_url(self, url: str) -> FetchResult:
        request = Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
            },
        )
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                final_url = response.geturl()
                content_type = response.headers.get("Content-Type", "").lower()
                charset = response.headers.get_content_charset() or "utf-8"
                body = response.read()
                text = body.decode(charset, errors="replace")
                return FetchResult(url=url, final_url=final_url, content_type=content_type, text=text)
        except Exception as exc:
            fallback = self._fetch_url_with_playwright(url)
            if fallback is not None:
                return fallback
            raise exc

    def _fetch_url_with_playwright(self, url: str) -> FetchResult | None:
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError:
            return None

        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                context = browser.new_context(user_agent=USER_AGENT)
                page = context.new_page()
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=20_000)
                    try:
                        page.wait_for_load_state("networkidle", timeout=5_000)
                    except Exception:
                        pass
                    content_type = "application/json" if page.content().lstrip().startswith("{") else "text/html"
                    return FetchResult(
                        url=url,
                        final_url=page.url,
                        content_type=content_type,
                        text=page.content(),
                    )
                finally:
                    page.close()
                    context.close()
                    browser.close()
        except PlaywrightError:
            return None

    def _discover_youtube_links(self, homepage_links: list[str]) -> list[str]:
        discovered: list[str] = []
        for link in homepage_links:
            parsed = urlparse(link)
            if parsed.netloc.lower() not in YOUTUBE_HOSTS:
                continue
            discovered.append(link)
        return _dedupe(discovered)

    def _discover_event_links(self, target: ResearchTarget, homepage_links: list[str]) -> list[str]:
        explicit_links: list[str] = []
        for link in homepage_links:
            if self._is_same_domain(link, target.domain) and any(keyword in link.lower() for keyword in EVENT_KEYWORDS):
                explicit_links.append(link)
        fallback_links = [urljoin(target.homepage_url, path) for path in KNOWN_EVENT_PATHS]
        return _dedupe([*explicit_links, *fallback_links])

    def _reddit_search_terms(
        self,
        target: ResearchTarget,
        *,
        request: ResearchRequest | None,
    ) -> list[str]:
        terms: list[str] = []
        competitor = target.competitor.strip()
        if competitor and competitor not in terms:
            terms.append(competitor)
        domain_root = target.domain.split(".")[0]
        if domain_root and domain_root not in terms:
            terms.append(domain_root)
        if request is not None:
            for keyword in request.focus_keywords()[:2]:
                query = f"{domain_root} {keyword}"
                if query not in terms:
                    terms.append(query)
        return terms[:3]

    def _parse_html_document(self, base_url: str, html: str) -> HTMLDocument:
        parser = _SimpleHTMLParser(base_url)
        parser.feed(html)
        return parser.to_document()

    def _extract_youtube_channel_id(self, html: str) -> str | None:
        patterns = (
            r'"channelId":"([^"]+)"',
            r'"externalId":"([^"]+)"',
            r'channel_id=([A-Za-z0-9_\-]+)',
        )
        for pattern in patterns:
            match = re.search(pattern, html)
            if match:
                return match.group(1)
        return None

    def _find_entry_text(self, entry: ET.Element, tags: set[str]) -> str | None:
        texts: list[str] = []
        for child in entry.iter():
            if _local_name(child.tag) in tags and child.text and child.text.strip():
                texts.append(child.text.strip())
        return " ".join(texts).strip() or None

    def _find_feed_link(self, entry: ET.Element) -> str | None:
        for child in entry:
            if _local_name(child.tag) != "link":
                continue
            href = child.attrib.get("href")
            if href:
                return href.strip()
            if child.text and child.text.strip():
                return child.text.strip()
        return None

    def _is_html(self, result: FetchResult) -> bool:
        return (
            "html" in result.content_type
            or result.text.lstrip().startswith("<!doctype html")
            or "<html" in result.text[:500].lower()
        )

    def _extract_published_at(self, html_doc: HTMLDocument) -> str | None:
        for key in (
            "article:published_time",
            "publish-date",
            "date",
            "datepublished",
            "pubdate",
            "parsely-pub-date",
            "og:updated_time",
        ):
            value = html_doc.meta.get(key)
            if value:
                return value
        return html_doc.time_values[0] if html_doc.time_values else None

    def _infer_event_section(self, url: str) -> str:
        lowered = url.lower()
        for token in EVENT_KEYWORDS:
            if token in lowered:
                return token
        return "events"

    def _format_reddit_timestamp(self, value: Any) -> str | None:
        if value is None:
            return None
        try:
            timestamp = float(value)
        except (TypeError, ValueError):
            return None
        from datetime import UTC, datetime

        return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()

    def _page_limit(self, request: ResearchRequest | None) -> int:
        if request is None:
            return 5
        return {"quick": 3, "standard": 5, "deep": 8}.get(request.depth, 5)

    def _is_same_domain(self, url: str, domain: str) -> bool:
        candidate_domain = urlparse(url).netloc.lower()
        normalized_domain = domain.lower()
        return candidate_domain == normalized_domain or candidate_domain.endswith(f".{normalized_domain}")

    def _clean_text(self, text: str) -> str:
        return " ".join(text.split())[:20000]

    def _compact_error(self, exc: Exception) -> str:
        message = " ".join(str(exc).split())
        return message[:300]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]

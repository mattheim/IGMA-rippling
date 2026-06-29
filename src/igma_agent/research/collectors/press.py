from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult

USER_AGENT = "IGMAResearchBot/0.1 (+public marketing analysis)"
REQUEST_TIMEOUT_SECONDS = 15
MAX_SURFACE_FETCHES = 4
KNOWN_SURFACE_PATHS = (
    "/press",
    "/news",
    "/newsroom",
    "/blog",
    "/company/news",
    "/release-notes",
    "/updates",
)
KNOWN_FEED_PATHS = (
    "/feed",
    "/rss.xml",
    "/atom.xml",
    "/blog/feed",
    "/news/feed",
)
SITEMAP_PATHS = ("/sitemap.xml", "/sitemap_index.xml")
ARTICLE_HINTS = ("press", "news", "blog", "release", "update", "announcement", "launch", "post")
DATE_PATH_PATTERN = re.compile(r"/20\d{2}/\d{1,2}/\d{1,2}/|/20\d{2}-\d{1,2}-\d{1,2}/")


@dataclass
class FetchResult:
    url: str
    final_url: str
    content_type: str
    text: str


@dataclass
class CandidateLink:
    url: str
    discovery_method: str
    score: int
    published_at: str | None = None
    title: str | None = None
    source_section: str | None = None


@dataclass
class HTMLDocument:
    title: str = ""
    text: str = ""
    links: list[str] = field(default_factory=list)
    feed_links: list[str] = field(default_factory=list)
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
        self.feed_links: list[str] = []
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
        if tag == "link":
            href = attr_map.get("href", "").strip()
            rel = attr_map.get("rel", "").lower()
            rel_tokens = set(rel.split())
            if "canonical" in rel_tokens and href:
                self.canonical_url = urljoin(self._base_url, href)
            if href and "alternate" in rel_tokens:
                link_type = attr_map.get("type", "").lower()
                if any(token in link_type for token in ("rss", "atom", "xml")):
                    self.feed_links.append(urljoin(self._base_url, href))
        if tag == "meta":
            key = attr_map.get("property") or attr_map.get("name")
            content = attr_map.get("content", "").strip()
            if key and content:
                self.meta[key.lower()] = content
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
            feed_links=_dedupe(self.feed_links),
            meta=self.meta,
            canonical_url=self.canonical_url,
            time_values=_dedupe(self.time_values),
        )


class PressCollector(SourceCollector):
    source_name = "press"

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
                notes=["Press/news collection needs a competitor domain such as `gusto.com`."],
                metadata={"target_competitor": target.competitor},
            )

        try:
            return self._collect_first_party(target, request=request, collected_at=collected_at)
        except HTTPError as exc:
            status = "blocked" if exc.code in {401, 403} else "error"
            return SourceResult(
                source_name=self.source_name,
                status=status,
                collected_at=collected_at,
                notes=[f"Failed to collect press/news pages: {self._compact_error(exc)}"],
                metadata={"target_domain": target.domain, "provider": "first_party"},
            )
        except (URLError, TimeoutError, ValueError) as exc:
            return SourceResult(
                source_name=self.source_name,
                status="error",
                collected_at=collected_at,
                notes=[f"Failed to collect press/news pages: {self._compact_error(exc)}"],
                metadata={"target_domain": target.domain, "provider": "first_party"},
            )

    def _collect_first_party(
        self,
        target: ResearchTarget,
        *,
        request: ResearchRequest | None,
        collected_at: str,
    ) -> SourceResult:
        page_limit = self._page_limit(request)
        notes: list[str] = []
        documents: list[CollectedDocument] = []
        fetched_urls: set[str] = set()
        surface_candidates: list[CandidateLink] = []
        article_candidates: dict[str, CandidateLink] = {}
        feed_urls: set[str] = set()

        for path in KNOWN_SURFACE_PATHS:
            surface_candidates.append(
                CandidateLink(
                    url=urljoin(target.homepage_url, path),
                    discovery_method="known_path",
                    score=12,
                    source_section=self._infer_source_section(path),
                )
            )

        for path in SITEMAP_PATHS:
            self._collect_from_sitemap(
                urljoin(target.homepage_url, path),
                target,
                request,
                article_candidates,
                surface_candidates,
                feed_urls,
                notes,
            )

        for path in KNOWN_FEED_PATHS:
            feed_urls.add(urljoin(target.homepage_url, path))

        ranked_surfaces = sorted(surface_candidates, key=lambda item: (-item.score, item.url))
        for candidate in ranked_surfaces[:MAX_SURFACE_FETCHES]:
            if len(documents) >= page_limit:
                break
            if candidate.url in fetched_urls:
                continue
            document = self._fetch_surface_document(candidate, target, notes)
            fetched_urls.add(candidate.url)
            if document is None:
                continue
            documents.append(document)
            for feed_url in document.metadata.get("feed_links", []):
                if self._is_same_domain(feed_url, target.domain):
                    feed_urls.add(feed_url)
            self._add_links_from_surface(
                target,
                request,
                document.discovered_urls,
                candidate.discovery_method,
                article_candidates,
                surface_candidates,
            )

        if len(documents) < page_limit:
            self._collect_from_homepage(
                target,
                request,
                article_candidates,
                surface_candidates,
                feed_urls,
                notes,
            )

        for feed_url in sorted(feed_urls):
            self._collect_from_feed(feed_url, target, request, article_candidates, notes)

        ranked_articles = sorted(
            article_candidates.values(),
            key=lambda candidate: (candidate.score, candidate.published_at or "", candidate.url),
            reverse=True,
        )
        for candidate in ranked_articles:
            if len(documents) >= page_limit:
                break
            if candidate.url in fetched_urls:
                continue
            article_document = self._fetch_article_document(candidate, target, notes)
            fetched_urls.add(candidate.url)
            if article_document is not None:
                documents.append(article_document)

        status = "success" if documents else "empty"
        if status == "empty":
            notes.append("No first-party press/news surfaces were discovered on the target domain.")
        coverage_level, coverage_reason = self._assess_coverage(documents)
        if status == "success" and coverage_level == "limited":
            notes.append(f"Press coverage is limited: {coverage_reason}")

        return SourceResult(
            source_name=self.source_name,
            status=status,
            collected_at=collected_at,
            documents=documents,
            notes=notes,
            metadata={
                "target_domain": target.domain,
                "pages_collected": len(documents),
                "provider": "first_party",
                "coverage_level": coverage_level,
                "coverage_reason": coverage_reason,
            },
        )

    def _collect_from_homepage(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None,
        article_candidates: dict[str, CandidateLink],
        surface_candidates: list[CandidateLink],
        feed_urls: set[str],
        notes: list[str],
    ) -> None:
        try:
            result = self._fetch_url(target.homepage_url)
        except Exception as exc:
            notes.append(f"Homepage link discovery skipped: {self._compact_error(exc)}")
            return

        if not self._is_html(result):
            return
        html_doc = self._parse_html_document(result.final_url, result.text)
        for feed_url in html_doc.feed_links:
            if self._is_same_domain(feed_url, target.domain):
                feed_urls.add(feed_url)
        self._add_links_from_surface(
            target,
            request,
            html_doc.links,
            "homepage_link",
            article_candidates,
            surface_candidates,
        )

    def _assess_coverage(self, documents: list[CollectedDocument]) -> tuple[str, str]:
        if not documents:
            return "none", "No press/news documents were collected."

        article_documents = [document for document in documents if document.page_type != "press-index"]
        if not article_documents:
            return "limited", "Only index-level press/news pages were collected."
        if any(document.metadata.get("published_at") for document in article_documents):
            return "strong", "At least one press/news article includes a timestamped recency signal."
        return "limited", "Article pages were collected without a clear published timestamp."

    def _collect_from_sitemap(
        self,
        sitemap_url: str,
        target: ResearchTarget,
        request: ResearchRequest | None,
        article_candidates: dict[str, CandidateLink],
        surface_candidates: list[CandidateLink],
        feed_urls: set[str],
        notes: list[str],
    ) -> None:
        try:
            result = self._fetch_url(sitemap_url)
        except Exception:
            return
        if "xml" not in result.content_type and not result.text.lstrip().startswith("<?xml"):
            return

        try:
            root = ET.fromstring(result.text)
        except ET.ParseError as exc:
            notes.append(f"Sitemap parse failed for {sitemap_url}: {self._compact_error(exc)}")
            return

        urls = [element.text.strip() for element in root.iter() if _local_name(element.tag) == "loc" and element.text]
        for url in urls:
            if not self._is_same_domain(url, target.domain):
                continue
            if url.endswith(".xml") and any(token in url for token in ("sitemap", "news")):
                continue
            if self._looks_like_feed(url):
                feed_urls.add(url)
                continue
            if self._looks_like_article_url(url):
                self._add_article_candidate(
                    article_candidates,
                    CandidateLink(
                        url=url,
                        discovery_method="sitemap",
                        score=self._score_article_url(url, request=request) + 2,
                        source_section=self._infer_source_section(url),
                    ),
                )
                continue
            if self._looks_like_surface_url(url):
                surface_candidates.append(
                    CandidateLink(
                        url=url,
                        discovery_method="sitemap",
                        score=8,
                        source_section=self._infer_source_section(url),
                    )
                )

    def _collect_from_feed(
        self,
        feed_url: str,
        target: ResearchTarget,
        request: ResearchRequest | None,
        article_candidates: dict[str, CandidateLink],
        notes: list[str],
    ) -> None:
        try:
            result = self._fetch_url(feed_url)
        except Exception as exc:
            notes.append(f"Feed discovery skipped for {feed_url}: {self._compact_error(exc)}")
            return

        try:
            root = ET.fromstring(result.text)
        except ET.ParseError as exc:
            notes.append(f"Feed parse failed for {feed_url}: {self._compact_error(exc)}")
            return

        for entry in root.iter():
            local = _local_name(entry.tag)
            if local not in {"item", "entry"}:
                continue
            url = self._find_feed_entry_link(entry)
            if not url or not self._is_same_domain(url, target.domain):
                continue
            title = self._find_entry_text(entry, {"title"})
            published_at = self._find_entry_text(entry, {"pubDate", "published", "updated"})
            self._add_article_candidate(
                article_candidates,
                CandidateLink(
                    url=url,
                    discovery_method="feed",
                    score=self._score_article_url(url, request=request) + 3,
                    published_at=published_at,
                    title=title,
                    source_section=self._infer_source_section(url),
                ),
            )

    def _fetch_surface_document(
        self,
        candidate: CandidateLink,
        target: ResearchTarget,
        notes: list[str],
    ) -> CollectedDocument | None:
        try:
            result = self._fetch_url(candidate.url)
        except Exception as exc:
            notes.append(f"Skipped {candidate.url}: {self._compact_error(exc)}")
            return None

        if not self._is_html(result) or not self._is_same_domain(result.final_url, target.domain):
            return None

        html_doc = self._parse_html_document(result.final_url, result.text)
        if not self._looks_like_press_surface(result.final_url, html_doc.title, html_doc.text):
            return None

        return CollectedDocument(
            url=candidate.url,
            final_url=result.final_url,
            title=html_doc.title or result.final_url,
            fetched_at=utc_now(),
            page_type="press-index",
            content_text=self._clean_text(html_doc.text),
            discovered_urls=[
                link for link in html_doc.links if self._is_same_domain(link, target.domain)
            ],
            metadata={
                "canonical_url": html_doc.canonical_url or result.final_url,
                "published_at": self._extract_published_at(html_doc),
                "article_type": "press_index",
                "source_section": candidate.source_section or self._infer_source_section(result.final_url),
                "discovery_method": candidate.discovery_method,
                "feed_links": html_doc.feed_links,
                "rendered_with": "urllib",
            },
        )

    def _fetch_article_document(
        self,
        candidate: CandidateLink,
        target: ResearchTarget,
        notes: list[str],
    ) -> CollectedDocument | None:
        try:
            result = self._fetch_url(candidate.url)
        except Exception as exc:
            notes.append(f"Skipped {candidate.url}: {self._compact_error(exc)}")
            return None

        if not self._is_html(result) or not self._is_same_domain(result.final_url, target.domain):
            return None

        html_doc = self._parse_html_document(result.final_url, result.text)
        article_type = self._infer_article_type(result.final_url, html_doc.title, html_doc.text)
        if article_type == "press-index":
            return None

        published_at = candidate.published_at or self._extract_published_at(html_doc)
        return CollectedDocument(
            url=candidate.url,
            final_url=result.final_url,
            title=html_doc.title or candidate.title or result.final_url,
            fetched_at=utc_now(),
            page_type=article_type,
            content_text=self._clean_text(html_doc.text),
            discovered_urls=[
                link for link in html_doc.links if self._is_same_domain(link, target.domain)
            ],
            metadata={
                "canonical_url": html_doc.canonical_url or result.final_url,
                "published_at": published_at,
                "article_type": article_type.replace("-", "_"),
                "source_section": candidate.source_section or self._infer_source_section(result.final_url),
                "discovery_method": candidate.discovery_method,
                "rendered_with": "urllib",
            },
        )

    def _fetch_url(self, url: str) -> FetchResult:
        request = Request(url, headers={"User-Agent": USER_AGENT})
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
                    return FetchResult(
                        url=url,
                        final_url=page.url,
                        content_type="text/html",
                        text=page.content(),
                    )
                finally:
                    page.close()
                    context.close()
                    browser.close()
        except PlaywrightError:
            return None

    def _add_links_from_surface(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None,
        links: list[str],
        discovery_method: str,
        article_candidates: dict[str, CandidateLink],
        surface_candidates: list[CandidateLink],
    ) -> None:
        for link in links:
            normalized = self._normalize_url(link)
            if not normalized or not self._is_same_domain(normalized, target.domain):
                continue
            if self._looks_like_article_url(normalized):
                self._add_article_candidate(
                    article_candidates,
                    CandidateLink(
                        url=normalized,
                        discovery_method=discovery_method,
                        score=self._score_article_url(normalized, request=request),
                        source_section=self._infer_source_section(normalized),
                    ),
                )
            elif self._looks_like_surface_url(normalized):
                surface_candidates.append(
                    CandidateLink(
                        url=normalized,
                        discovery_method=discovery_method,
                        score=6,
                        source_section=self._infer_source_section(normalized),
                    )
                )

    def _add_article_candidate(
        self,
        article_candidates: dict[str, CandidateLink],
        candidate: CandidateLink,
    ) -> None:
        existing = article_candidates.get(candidate.url)
        if existing is None or candidate.score > existing.score:
            article_candidates[candidate.url] = candidate
            return
        if existing.published_at is None and candidate.published_at is not None:
            existing.published_at = candidate.published_at
        if existing.title is None and candidate.title is not None:
            existing.title = candidate.title

    def _score_article_url(self, url: str, request: ResearchRequest | None = None) -> int:
        lowered = url.lower()
        score = 0
        for token in ARTICLE_HINTS:
            if token in lowered:
                score += 3
        if DATE_PATH_PATTERN.search(lowered):
            score += 2
        if request is not None:
            for keyword in request.focus_keywords():
                if keyword in lowered:
                    score += 2
        if any(token in lowered for token in ("category", "tag", "author", "page/")):
            score -= 3
        return score

    def _page_limit(self, request: ResearchRequest | None) -> int:
        if request is None:
            return 5
        return {"quick": 3, "standard": 5, "deep": 8}.get(request.depth, 5)

    def _is_html(self, result: FetchResult) -> bool:
        return "html" in result.content_type or result.text.lstrip().startswith("<!doctype html") or "<html" in result.text[:500].lower()

    def _parse_html_document(self, base_url: str, html: str) -> HTMLDocument:
        parser = _SimpleHTMLParser(base_url)
        parser.feed(html)
        return parser.to_document()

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

    def _looks_like_press_surface(self, url: str, title: str, text: str) -> bool:
        lowered = f"{url} {title} {text[:400]}".lower()
        return any(token in lowered for token in ("newsroom", "press", "latest news", "blog", "release notes", "updates"))

    def _looks_like_surface_url(self, url: str) -> bool:
        lowered = url.lower()
        return any(f"/{token}" in lowered for token in ("press", "news", "newsroom", "blog", "release-notes", "updates"))

    def _looks_like_article_url(self, url: str) -> bool:
        lowered = url.lower()
        if not self._looks_like_surface_url(lowered):
            return False
        if any(lowered.rstrip("/").endswith(path) for path in KNOWN_SURFACE_PATHS):
            return False
        if any(token in lowered for token in ("category", "tag", "author", "/page/")):
            return False
        return DATE_PATH_PATTERN.search(lowered) is not None or lowered.count("/") >= 4

    def _looks_like_feed(self, url: str) -> bool:
        lowered = url.lower()
        return any(token in lowered for token in ("feed", "rss", "atom.xml"))

    def _infer_article_type(self, url: str, title: str, text: str) -> str:
        lowered = f"{url} {title} {text[:600]}".lower()
        if any(token in lowered for token in ("release notes", "release-notes", "changelog", "product update", "what's new")):
            return "product-update"
        if any(token in lowered for token in ("press release", "media contact", "for immediate release")):
            return "press-release"
        if "/blog/" in lowered or lowered.rstrip("/").endswith("/blog"):
            return "blog-post"
        if self._looks_like_press_surface(url, title, text) and lowered.count("/") <= 4:
            return "press-index"
        return "news-article"

    def _infer_source_section(self, value: str) -> str:
        lowered = value.lower()
        for token in ("newsroom", "press", "news", "blog", "release-notes", "updates"):
            if token in lowered:
                return token
        return "press"

    def _normalize_url(self, url: str) -> str | None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return None
        return parsed._replace(fragment="").geturl()

    def _is_same_domain(self, url: str, domain: str) -> bool:
        candidate_domain = urlparse(url).netloc.lower()
        normalized_domain = domain.lower()
        return candidate_domain == normalized_domain or candidate_domain.endswith(f".{normalized_domain}")

    def _clean_text(self, text: str) -> str:
        return " ".join(text.split())[:20000]

    def _find_feed_entry_link(self, entry: ET.Element) -> str | None:
        for child in entry:
            if _local_name(child.tag) == "link":
                href = child.attrib.get("href")
                if href:
                    return href.strip()
                if child.text and child.text.strip():
                    return child.text.strip()
        return None

    def _find_entry_text(self, entry: ET.Element, tags: set[str]) -> str | None:
        for child in entry:
            if _local_name(child.tag) in tags and child.text and child.text.strip():
                return child.text.strip()
        return None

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

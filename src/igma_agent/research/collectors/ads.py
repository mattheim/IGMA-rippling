from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus, urljoin, urlparse
from urllib.request import Request, urlopen

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult

USER_AGENT = "IGMAResearchBot/0.1 (+public marketing analysis)"
REQUEST_TIMEOUT_SECONDS = 15
MAX_PROVIDER_DOCUMENTS = 3
META_SEARCH_URL = (
    "https://www.facebook.com/ads/library/"
    "?active_status=all&ad_type=all&country=ALL&media_type=all"
    "&search_type=keyword_unordered&q={query}"
)
GOOGLE_SEARCH_URL = "https://adstransparency.google.com/?region=US&searchTerm={query}"
CTA_HINTS = (
    "learn more",
    "get demo",
    "request demo",
    "book demo",
    "start free",
    "sign up",
    "contact sales",
    "see pricing",
    "watch demo",
    "get started",
)
HEADLINE_HINTS = ("payroll", "hr", "benefits", "finance", "it", "platform", "global", "compliance")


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
    images: list[str] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)


class _SimpleHTMLParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._inside_title = False
        self._skip_depth = 0
        self._text_parts: list[str] = []
        self._title_parts: list[str] = []
        self.links: list[str] = []
        self.images: list[str] = []
        self.meta: dict[str, str] = {}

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
        if tag == "img":
            src = attr_map.get("src", "").strip()
            if src:
                self.images.append(urljoin(self._base_url, src))
        if tag == "meta":
            key = attr_map.get("property") or attr_map.get("name")
            content = attr_map.get("content", "").strip()
            if key and content:
                self.meta[key.lower()] = content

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
            images=_dedupe(self.images),
            meta=self.meta,
        )


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    query_label: str
    search_url: str


class AdsLibraryCollector(SourceCollector):
    source_name = "ads"

    def collect(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None = None,
    ) -> SourceResult:
        collected_at = utc_now()
        queries = self._build_queries(target)
        if not queries:
            return SourceResult(
                source_name=self.source_name,
                status="unavailable",
                collected_at=collected_at,
                notes=["Ads collection needs a competitor name or domain to search public ad libraries."],
                metadata={"target_competitor": target.competitor},
            )

        provider_notes: list[str] = []
        documents: list[CollectedDocument] = []

        for provider in self._providers():
            provider_documents = self._collect_provider(provider, queries, request=request, notes=provider_notes)
            documents.extend(provider_documents)

        deduped_documents = self._dedupe_documents(documents)
        status = "success" if deduped_documents else "empty"
        if not deduped_documents:
            provider_notes.append(
                "No public paid-ad documents were collected from official transparency surfaces without login."
            )
        coverage_level, coverage_reason = self._assess_coverage(deduped_documents)
        if status == "success" and coverage_level == "limited":
            provider_notes.append(f"Ads coverage is limited: {coverage_reason}")

        return SourceResult(
            source_name=self.source_name,
            status=status,
            collected_at=collected_at,
            documents=deduped_documents,
            notes=provider_notes,
            metadata={
                "target_domain": target.domain,
                "query_candidates": queries,
                "login_required": False,
                "coverage_level": coverage_level,
                "coverage_reason": coverage_reason,
            },
        )

    def _collect_provider(
        self,
        provider: ProviderConfig,
        queries: list[str],
        *,
        request: ResearchRequest | None,
        notes: list[str],
    ) -> list[CollectedDocument]:
        provider_documents: list[CollectedDocument] = []

        for query in queries:
            url = provider.search_url.format(query=quote_plus(query))
            try:
                fetched = self._fetch_url(url)
            except HTTPError as exc:
                message = self._compact_error(exc)
                if exc.code in {401, 403}:
                    notes.append(
                        f"{provider.query_label} public access was blocked for query '{query}' without login: {message}"
                    )
                else:
                    notes.append(f"{provider.query_label} returned an error for query '{query}': {message}")
                continue
            except (URLError, TimeoutError, ValueError) as exc:
                notes.append(f"{provider.query_label} could not be reached for query '{query}': {self._compact_error(exc)}")
                continue

            if not self._is_html(fetched):
                notes.append(f"{provider.query_label} did not return HTML for query '{query}'.")
                continue

            html_document = self._parse_html_document(fetched.final_url, fetched.text)
            documents = self._extract_ad_documents(
                provider=provider,
                query=query,
                fetched=fetched,
                html_document=html_document,
                request=request,
            )
            if documents:
                provider_documents.extend(documents[:MAX_PROVIDER_DOCUMENTS])
                break

            notes.append(
                f"{provider.query_label} returned no clearly parseable public ad cards for query '{query}'."
            )

        return provider_documents

    def _extract_ad_documents(
        self,
        *,
        provider: ProviderConfig,
        query: str,
        fetched: FetchResult,
        html_document: HTMLDocument,
        request: ResearchRequest | None,
    ) -> list[CollectedDocument]:
        cards = self._extract_structured_cards(fetched.text, provider=provider.name)
        collection_method = "structured_public_html"
        if not cards:
            cards = self._extract_text_cards(html_document.text, provider=provider.name)
            collection_method = "heuristic_text_shell"

        documents: list[CollectedDocument] = []
        for index, card in enumerate(cards[:MAX_PROVIDER_DOCUMENTS], start=1):
            headline = card.get("headline") or f"{provider.query_label} ad result {index}"
            body = card.get("body") or headline
            cta = card.get("cta")
            landing_page = card.get("landing_page") or fetched.final_url
            full_text = " ".join(part for part in (headline, body, cta) if part).strip()
            tags = self._theme_tags(headline, body, cta, provider=provider.name)
            documents.append(
                CollectedDocument(
                    url=fetched.url,
                    final_url=landing_page,
                    title=headline,
                    fetched_at=utc_now(),
                    page_type="ad-creative",
                    content_text=full_text[:4000],
                    metadata={
                        "platform": provider.name,
                        "advertiser_name": card.get("advertiser_name") or query,
                        "creative_headline": headline,
                        "creative_description": body,
                        "cta_text": cta,
                        "landing_page": landing_page,
                        "ad_format": card.get("ad_format") or "unknown",
                        "first_seen": card.get("first_seen"),
                        "last_seen": card.get("last_seen"),
                        "disclaimer": card.get("disclaimer"),
                        "snapshot_url": fetched.final_url,
                        "collection_method": collection_method,
                        "login_required": False,
                        "query_used": query,
                        "theme_tags": tags,
                    },
                )
            )

        if documents:
            return documents

        condensed = self._clean_text(html_document.text)
        if not condensed:
            return []
        return [
            CollectedDocument(
                url=fetched.url,
                final_url=fetched.final_url,
                title=html_document.title or f"{provider.query_label} search results",
                fetched_at=utc_now(),
                page_type="ad-search-results",
                content_text=condensed[:6000],
                discovered_urls=html_document.links[:20],
                metadata={
                    "platform": provider.name,
                    "advertiser_name": query,
                    "collection_method": "public_html",
                    "login_required": False,
                    "query_used": query,
                    "result_type": "search_results_page",
                    "theme_tags": self._theme_tags(condensed, "", "", provider=provider.name),
                    "focus_keywords": request.focus_keywords() if request else [],
                },
            )
        ]

    def _extract_structured_cards(self, html: str, *, provider: str) -> list[dict[str, str]]:
        cards: list[dict[str, str]] = []
        pattern = re.compile(
            r"<(?:article|div)[^>]*data-ad-card[^>]*>(.*?)</(?:article|div)>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for block in pattern.findall(html):
            headline = self._extract_attr_text(block, "data-headline")
            body = self._extract_attr_text(block, "data-body")
            cta = self._extract_attr_text(block, "data-cta")
            advertiser_name = self._extract_attr_text(block, "data-advertiser")
            landing_page = self._extract_href(block)
            first_seen = self._extract_attr_value(block, "data-first-seen")
            last_seen = self._extract_attr_value(block, "data-last-seen")
            ad_format = self._extract_attr_value(block, "data-format")
            if not any((headline, body, cta)):
                continue
            cards.append(
                {
                    "headline": headline,
                    "body": body,
                    "cta": cta,
                    "advertiser_name": advertiser_name,
                    "landing_page": landing_page,
                    "first_seen": first_seen,
                    "last_seen": last_seen,
                    "ad_format": ad_format,
                    "disclaimer": provider,
                }
            )
        return cards

    def _extract_text_cards(self, text: str, *, provider: str) -> list[dict[str, str]]:
        collapsed = self._clean_text(text)
        if not collapsed:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", collapsed)
        cards: list[dict[str, str]] = []
        current: list[str] = []

        for sentence in sentences:
            lowered = sentence.lower()
            looks_like_break = "ad library" in lowered or "ads transparency" in lowered or "sponsored" in lowered
            if looks_like_break and current:
                cards.append(self._text_card_from_lines(current, provider=provider))
                current = []
                continue
            current.append(sentence)
            if any(cta in lowered for cta in CTA_HINTS):
                cards.append(self._text_card_from_lines(current, provider=provider))
                current = []

        if current:
            cards.append(self._text_card_from_lines(current, provider=provider))

        return [card for card in cards if card.get("headline") or card.get("body")]

    def _text_card_from_lines(self, lines: list[str], *, provider: str) -> dict[str, str]:
        merged = " ".join(line.strip() for line in lines if line.strip())
        headline = next((line.strip() for line in lines if any(hint in line.lower() for hint in HEADLINE_HINTS)), "")
        cta = next((cta for cta in CTA_HINTS if cta in merged.lower()), "")
        return {
            "headline": headline[:180] or merged[:180],
            "body": merged[:500],
            "cta": cta.title() if cta else "",
            "advertiser_name": "",
            "landing_page": "",
            "first_seen": "",
            "last_seen": "",
            "ad_format": "unknown",
            "disclaimer": provider,
        }

    def _build_queries(self, target: ResearchTarget) -> list[str]:
        queries: list[str] = []
        for raw in (target.competitor, target.domain, self._brand_from_domain(target.domain)):
            value = (raw or "").strip()
            if value and value not in queries:
                queries.append(value)
        return queries

    def _brand_from_domain(self, domain: str) -> str:
        candidate = domain.split(".")[0].replace("-", " ").strip()
        return candidate

    def _providers(self) -> list[ProviderConfig]:
        return [
            ProviderConfig(name="google", query_label="Google Ads Transparency Center", search_url=GOOGLE_SEARCH_URL),
            ProviderConfig(name="meta", query_label="Meta Ad Library", search_url=META_SEARCH_URL),
        ]

    def _fetch_url(self, url: str) -> FetchResult:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            content_type = response.headers.get("Content-Type", "text/html")
            final_url = response.geturl()
            text = response.read().decode("utf-8", errors="ignore")
        return FetchResult(url=url, final_url=final_url, content_type=content_type, text=text)

    def _parse_html_document(self, base_url: str, html: str) -> HTMLDocument:
        parser = _SimpleHTMLParser(base_url)
        parser.feed(html)
        parser.close()
        return parser.to_document()

    def _dedupe_documents(self, documents: list[CollectedDocument]) -> list[CollectedDocument]:
        deduped: list[CollectedDocument] = []
        seen: set[tuple[str, str, str]] = set()
        for document in documents:
            key = (
                document.metadata.get("platform", ""),
                document.title.strip(),
                document.metadata.get("cta_text", "") or document.final_url,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(document)
        return deduped

    def _assess_coverage(self, documents: list[CollectedDocument]) -> tuple[str, str]:
        if not documents:
            return "none", "No public ad-library documents were collected."

        creative_documents = [
            document
            for document in documents
            if document.page_type == "ad-creative"
            and document.metadata.get("collection_method") != "heuristic_text_shell"
        ]
        if creative_documents:
            return "strong", "At least one ad-like creative artifact was parsed from a public transparency surface."
        if any(
            document.page_type == "ad-search-results"
            or document.metadata.get("collection_method") == "heuristic_text_shell"
            for document in documents
        ):
            return "limited", "Only public search shell pages or heuristic text shells were captured without clearly parseable ad creatives."
        return "limited", "Collected ad documents are weak for messaging analysis."

    def _extract_attr_text(self, html: str, attr_name: str) -> str:
        pattern = re.compile(
            rf"<[^>]*{attr_name}[^>]*>(.*?)</[^>]+>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        match = pattern.search(html)
        if not match:
            return ""
        return self._clean_text(self._strip_tags(match.group(1)))[:500]

    def _extract_attr_value(self, html: str, attr_name: str) -> str:
        pattern = re.compile(
            rf'{attr_name}="([^"]+)"|{attr_name}=\'([^\']+)\'',
            flags=re.IGNORECASE,
        )
        match = pattern.search(html)
        if not match:
            return ""
        return (match.group(1) or match.group(2) or "").strip()

    def _extract_href(self, html: str) -> str:
        pattern = re.compile(r'href="([^"]+)"|href=\'([^\']+)\'', flags=re.IGNORECASE)
        match = pattern.search(html)
        if not match:
            return ""
        href = (match.group(1) or match.group(2) or "").strip()
        return href

    def _strip_tags(self, value: str) -> str:
        return re.sub(r"<[^>]+>", " ", value)

    def _theme_tags(self, headline: str, body: str, cta: str, *, provider: str) -> list[str]:
        text = f"{headline} {body} {cta}".lower()
        tags: list[str] = [provider, "paid-ads"]
        keyword_map = {
            "demo": "demo-cta",
            "free": "free-offer",
            "pricing": "pricing",
            "small business": "smb",
            "startup": "startups",
            "enterprise": "enterprise",
            "global": "global",
            "payroll": "payroll",
            "hr": "hr",
            "finance": "finance",
            "compliance": "compliance",
            "automation": "automation",
            "all-in-one": "platform",
        }
        for token, tag in keyword_map.items():
            if token in text and tag not in tags:
                tags.append(tag)
        return tags[:6]

    def _is_html(self, fetched: FetchResult) -> bool:
        return "html" in fetched.content_type.lower() or fetched.text.lstrip().startswith("<")

    def _clean_text(self, text: str) -> str:
        return " ".join(text.split())[:20000]

    def _compact_error(self, exc: Exception) -> str:
        return " ".join(str(exc).split())[:300]


def _dedupe(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped

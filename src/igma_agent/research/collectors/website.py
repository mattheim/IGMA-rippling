from __future__ import annotations

from typing import Any
from urllib.parse import urljoin, urlparse

from igma_agent.models import utc_now
from igma_agent.research.base import SourceCollector
from igma_agent.research.models import CollectedDocument, ResearchRequest, ResearchTarget, SourceResult


MAX_PAGES = 5
GOTO_TIMEOUT_MS = 20_000
NETWORK_IDLE_TIMEOUT_MS = 5_000
USER_AGENT = "IGMAResearchBot/0.1 (+public marketing analysis)"
KEYWORD_PRIORITIES = (
    "pricing",
    "product",
    "products",
    "platform",
    "solutions",
    "payroll",
    "hr",
    "it",
    "finance",
    "spend",
    "workforce",
    "customers",
)


class WebsiteCollector(SourceCollector):
    source_name = "website"

    def collect(
        self,
        target: ResearchTarget,
        request: ResearchRequest | None = None,
    ) -> SourceResult:
        collected_at = utc_now()
        page_limit = self._page_limit(request)

        if not target.domain or not target.homepage_url:
            return SourceResult(
                source_name=self.source_name,
                status="unavailable",
                collected_at=collected_at,
                notes=[
                    (
                        "Website collection needs a domain or URL target. A plain competitor "
                        "name is not enough for this collector yet."
                    )
                ],
                metadata={"target_competitor": target.competitor},
            )

        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError:
            return SourceResult(
                source_name=self.source_name,
                status="unavailable",
                collected_at=collected_at,
                notes=[
                    "Playwright is not installed. Run `pip install -e .` to install project dependencies.",
                ],
                metadata={"target_domain": target.domain},
            )

        documents: list[CollectedDocument] = []
        notes: list[str] = []

        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                context = browser.new_context(user_agent=USER_AGENT)

                try:
                    homepage = self._fetch_page(context, target.homepage_url)
                    documents.append(homepage)

                    candidate_urls = self._select_candidate_urls(
                        target,
                        homepage.discovered_urls,
                        request=request,
                        page_limit=page_limit,
                    )
                    for url in candidate_urls:
                        if len(documents) >= page_limit:
                            break
                        try:
                            documents.append(self._fetch_page(context, url))
                        except PlaywrightError as exc:
                            notes.append(f"Skipped {url}: {self._compact_error(exc)}")
                finally:
                    context.close()
                    browser.close()
        except PlaywrightError as exc:
            message = self._compact_error(exc)
            status = "blocked" if self._is_access_error(message) else "error"
            return SourceResult(
                source_name=self.source_name,
                status=status,
                collected_at=collected_at,
                notes=[f"Failed to collect website pages: {message}"],
                metadata={"target_domain": target.domain},
            )

        status = "success" if documents else "empty"
        coverage_level, coverage_reason = self._assess_coverage(documents, request=request)
        if status == "success" and coverage_level == "limited":
            notes.append(f"Website coverage is limited: {coverage_reason}")
        return SourceResult(
            source_name=self.source_name,
            status=status,
            collected_at=collected_at,
            documents=documents,
            notes=notes,
            metadata={
                "target_domain": target.domain,
                "pages_collected": len(documents),
                "coverage_level": coverage_level,
                "coverage_reason": coverage_reason,
            },
        )

    def _fetch_page(self, context: Any, url: str) -> CollectedDocument:
        page = context.new_page()

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=GOTO_TIMEOUT_MS)
            try:
                page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_TIMEOUT_MS)
            except Exception:
                pass

            final_url = page.url
            title = page.title().strip() or final_url
            text = self._clean_text(
                page.evaluate("() => document.body ? document.body.innerText : ''") or ""
            )
            discovered_urls = self._normalize_links(
                final_url,
                page.eval_on_selector_all(
                    "a[href]",
                    "elements => elements.map(element => element.href).filter(Boolean)",
                ),
            )

            return CollectedDocument(
                url=url,
                final_url=final_url,
                title=title,
                fetched_at=utc_now(),
                page_type=self._guess_page_type(final_url, title),
                content_text=text,
                discovered_urls=discovered_urls,
                metadata={
                    "content_length_chars": len(text),
                    "rendered_with": "playwright",
                },
            )
        finally:
            page.close()

    def _select_candidate_urls(
        self,
        target: ResearchTarget,
        discovered_urls: list[str],
        request: ResearchRequest | None,
        page_limit: int,
    ) -> list[str]:
        seen: set[str] = {target.homepage_url.rstrip("/")}
        ranked: list[tuple[int, str]] = []

        for url in discovered_urls:
            normalized = url.rstrip("/")
            if normalized in seen:
                continue
            seen.add(normalized)

            if urlparse(normalized).netloc != target.domain:
                continue

            priority = self._score_url(normalized, request=request)
            if priority == 0:
                continue
            ranked.append((priority, normalized))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [url for _, url in ranked[: max(page_limit - 1, 0)]]

    def _normalize_links(self, base_url: str, links: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()

        for link in links:
            absolute = urljoin(base_url, link)
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"}:
                continue
            clean = parsed._replace(fragment="").geturl()
            if clean not in seen:
                normalized.append(clean)
                seen.add(clean)

        return normalized

    def _clean_text(self, text: str) -> str:
        return " ".join(text.split())[:20000]

    def _guess_page_type(self, url: str, title: str) -> str:
        lowered = f"{url} {title}".lower()
        if "pricing" in lowered:
            return "pricing"
        if "customer" in lowered or "case-study" in lowered:
            return "customer-story"
        if any(keyword in lowered for keyword in ("product", "platform", "solutions")):
            return "product"

        parsed = urlparse(url)
        homepage_url = parsed._replace(path="", query="", fragment="").geturl().rstrip("/")
        return "homepage" if url.rstrip("/") == homepage_url else "generic"

    def _score_url(self, url: str, request: ResearchRequest | None = None) -> int:
        lowered = url.lower()
        score = 0
        for index, keyword in enumerate(KEYWORD_PRIORITIES):
            if keyword in lowered:
                score += len(KEYWORD_PRIORITIES) - index
        if request is not None:
            for focus_keyword in request.focus_keywords():
                if focus_keyword in lowered:
                    score += 3
        return score

    def _page_limit(self, request: ResearchRequest | None) -> int:
        if request is None:
            return MAX_PAGES
        return {"quick": 3, "standard": MAX_PAGES, "deep": 7}.get(request.depth, MAX_PAGES)

    def _compact_error(self, exc: Exception) -> str:
        message = " ".join(str(exc).split())
        return message[:300]

    def _is_access_error(self, message: str) -> bool:
        lowered = message.lower()
        return any(token in lowered for token in ("403", "401", "access denied", "forbidden"))

    def _assess_coverage(
        self,
        documents: list[CollectedDocument],
        *,
        request: ResearchRequest | None,
    ) -> tuple[str, str]:
        if not documents:
            return "none", "No website documents were collected."

        page_types = {document.page_type for document in documents}
        has_homepage = "homepage" in page_types
        has_core_page = bool(page_types.intersection({"pricing", "product", "customer-story"}))
        has_secondary_page = len(documents) >= 2 and any(document.page_type != "homepage" for document in documents)

        if has_homepage and has_core_page:
            return "strong", "Homepage coverage is supported by product, pricing, or customer pages."
        if has_homepage and has_secondary_page and request and any(
            area in request.focus_areas for area in ("positioning", "messaging", "target audience")
        ):
            return "strong", "Homepage coverage includes a second marketing page aligned with the request."
        if has_homepage and not has_secondary_page:
            return "limited", "Only the homepage was collected."
        if not has_homepage and has_core_page:
            return "limited", "Core marketing pages were collected without homepage context."
        return "limited", "Collected pages are generic and may miss stronger product or pricing evidence."

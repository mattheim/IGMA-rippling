from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, Field

from igma_agent.models import utc_now
from igma_agent.research.analyzers.base import (
    build_key_findings,
    infer_overall_confidence,
    summarize_documents_used,
)
from igma_agent.research.models import (
    AnalyzedSourceResult,
    Claim,
    ClaimCategory,
    CollectedDocument,
    ConfidenceLevel,
    ResearchRequest,
    ResearchTarget,
    SourceResult,
    WebsiteAnalysisResult,
)
from igma_agent.services.llm import LLMService


class ClaimModel(BaseModel):
    claim_text: str
    claim_category: ClaimCategory
    source_url: str
    page_type: str
    supporting_snippet: str
    confidence: ConfidenceLevel
    source_date: str | None = None
    theme_tags: list[str] = Field(default_factory=list)


class WebsiteAnalysisResultModel(BaseModel):
    claims: list[ClaimModel] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


_CATEGORY_DEFAULTS: dict[str, tuple[str, list[str], str]] = {
    "homepage": ("positioning", ["brand", "core-message"], "medium"),
    "pricing": ("pricing", ["pricing", "value"], "high"),
    "product": ("messaging", ["product", "solution"], "medium"),
    "customer-story": ("proof_point", ["customer", "proof"], "medium"),
    "generic": ("messaging", ["website"], "low"),
}


def analyze_website_documents(
    competitor: str,
    documents: list[CollectedDocument],
    llm_service: LLMService | None = None,
    request: ResearchRequest | None = None,
) -> WebsiteAnalysisResult:
    """Create a minimum viable set of structured claims from website documents.

    Uses the shared LLM service when available, while preserving a deterministic
    fallback path if model extraction fails or is not configured yet.
    """
    notes: list[str] = []

    if not documents:
        notes.append("No website documents were provided to the analyzer.")
        return WebsiteAnalysisResult(
            competitor=competitor,
            analyzed_at=utc_now(),
            claims=[],
            notes=notes,
        )

    if llm_service is not None:
        try:
            parsed = llm_service.generate_structured(
                instructions=(
                    "You extract public-facing marketing claims from competitor website pages. "
                    "Return only evidence-backed claims grounded in the provided documents."
                ),
                user_input=build_website_claim_extraction_prompt(
                    competitor,
                    documents,
                    request=request,
                ),
                response_model=WebsiteAnalysisResultModel,
            )
            return WebsiteAnalysisResult(
                competitor=competitor,
                analyzed_at=utc_now(),
                claims=[
                    Claim(
                        claim_text=claim.claim_text,
                        claim_category=claim.claim_category,
                        source_url=claim.source_url,
                        page_type=claim.page_type,
                        supporting_snippet=claim.supporting_snippet,
                        confidence=claim.confidence,
                        source_date=claim.source_date,
                        theme_tags=list(claim.theme_tags),
                    )
                    for claim in parsed.claims
                ],
                notes=list(parsed.notes),
            )
        except Exception as exc:
            notes.append(f"Structured LLM extraction failed, used fallback analyzer instead: {exc}")

    claims: list[Claim] = []
    for document in documents:
        snippet = _excerpt(document.content_text)
        category, theme_tags, confidence = _CATEGORY_DEFAULTS.get(
            document.page_type,
            _CATEGORY_DEFAULTS["generic"],
        )
        title_fragment = _clean_title(document.title)

        claims.append(
            Claim(
                claim_text=f"{competitor} presents '{title_fragment}' on its {document.page_type} page.",
                claim_category=category,
                source_url=document.final_url,
                page_type=document.page_type,
                supporting_snippet=snippet,
                confidence=confidence,
                source_date=document.metadata.get("published_at"),
                theme_tags=list(theme_tags),
            )
        )

        keyword_tags = _keyword_tags(document.content_text)
        if keyword_tags:
            claims.append(
                Claim(
                    claim_text=(
                        f"{competitor} repeatedly emphasizes {', '.join(keyword_tags[:3])} "
                        f"on this {document.page_type} page."
                    ),
                    claim_category=_infer_category_from_tags(document.page_type, keyword_tags),
                        source_url=document.final_url,
                        page_type=document.page_type,
                        supporting_snippet=snippet,
                        confidence="medium",
                        source_date=document.metadata.get("published_at"),
                        theme_tags=keyword_tags,
                    )
            )

    return WebsiteAnalysisResult(
        competitor=competitor,
        analyzed_at=utc_now(),
        claims=claims,
        notes=notes,
    )


def build_website_claim_extraction_prompt(
    competitor: str,
    documents: list[CollectedDocument],
    request: ResearchRequest | None = None,
) -> str:
    """Prepare a structured extraction prompt for a future LLM-backed analyzer."""

    document_blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        document_blocks.append(
            "\n".join(
                [
                    f"Document {index}",
                    f"URL: {document.final_url}",
                    f"Page type: {document.page_type}",
                    f"Title: {document.title}",
                    f"Text excerpt: {_excerpt(document.content_text, limit=1500)}",
                ]
            )
        )

    return "\n\n".join(
        [
            f"Competitor: {competitor}",
            f"Research goal: {request.research_goal if request else 'General website positioning analysis.'}",
            f"Focus areas: {', '.join(request.focus_areas) if request and request.focus_areas else 'general messaging'}",
            "Analyze the provided website documents and extract public marketing claims.",
            "Return a JSON object with `claims` and optional `notes`.",
            "Each claim must include: claim_text, claim_category, source_url, page_type, supporting_snippet, confidence, source_date, theme_tags.",
            "Allowed claim_category values: positioning, messaging, audience, pricing, differentiation, proof_point.",
            "Allowed confidence values: low, medium, high.",
            "Base claims only on the provided documents.",
            "Prefer 1-3 high-value claims per document and avoid duplicates.",
            "",
            "\n\n".join(document_blocks),
        ]
    )


def analyze_website_source(
    target: ResearchTarget,
    source_result: SourceResult,
    request: ResearchRequest,
    llm_service: LLMService | None = None,
) -> AnalyzedSourceResult:
    website_analysis = analyze_website_documents(
        competitor=target.competitor,
        documents=source_result.documents,
        llm_service=llm_service,
        request=request,
    )
    summary = _build_summary(website_analysis)
    notes = [*source_result.notes, *website_analysis.notes]
    documents_used = summarize_documents_used(source_result)
    notable_gaps = _build_notable_gaps(source_result, website_analysis.claims, notes)
    return AnalyzedSourceResult(
        source_name=source_result.source_name,
        collection_status=source_result.status,
        analyzed_at=website_analysis.analyzed_at,
        summary=summary,
        claims=website_analysis.claims,
        key_findings=build_key_findings(website_analysis.claims),
        notable_gaps=notable_gaps,
        confidence=infer_overall_confidence(
            collection_status=source_result.status,
            claims=website_analysis.claims,
            documents=documents_used,
            notes=notes,
        ),
        documents_used=documents_used,
        notes=notes,
        metadata={
            "documents_collected": len(source_result.documents),
            "coverage_level": source_result.metadata.get("coverage_level"),
            "coverage_reason": source_result.metadata.get("coverage_reason"),
        },
    )


def _excerpt(text: str, limit: int = 280) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit]


def _clean_title(title: str) -> str:
    return " ".join(title.split())[:120]


def _keyword_tags(text: str) -> list[str]:
    keyword_map = {
        "payroll": ["payroll"],
        "benefits": ["benefits"],
        "hr": ["hr"],
        "pricing": ["pricing", "transparency"],
        "startup": ["startups"],
        "solo": ["solopreneurs"],
        "small business": ["smb"],
        "switch": ["switching", "competitive-displacement"],
        "simple": ["simplicity"],
        "transparent": ["transparency"],
        "compliance": ["compliance"],
        "all-in-one": ["all-in-one"],
    }
    lowered = text.lower()
    counts = Counter(tag for term, tags in keyword_map.items() if term in lowered for tag in tags)
    return [tag for tag, _ in counts.most_common(4)]


def _infer_category_from_tags(page_type: str, tags: list[str]) -> str:
    if page_type == "pricing" or "pricing" in tags:
        return "pricing"
    if "startups" in tags or "solopreneurs" in tags or "smb" in tags:
        return "audience"
    if "competitive-displacement" in tags:
        return "differentiation"
    return "messaging"


def _build_summary(result: WebsiteAnalysisResult) -> str:
    if result.claims:
        top_claim = result.claims[0]
        return f"Website analysis found {len(result.claims)} claims led by {top_claim.claim_category} messaging."
    return "Website analysis returned no claims."


def _build_notable_gaps(
    source_result: SourceResult,
    claims: list[Claim],
    notes: list[str],
) -> list[str]:
    gaps: list[str] = []
    if source_result.status != "success":
        gaps.append("Website collection did not complete successfully.")
    if not source_result.documents:
        gaps.append("No website documents were collected.")
    if not claims:
        gaps.append("No evidence-backed website claims were extracted.")
    if len(source_result.documents) < 2:
        gaps.append("Website coverage is thin and may miss product or pricing context.")
    if any("fallback" in note.lower() for note in notes):
        gaps.append("Website claims were produced by deterministic fallback analysis.")
    return gaps

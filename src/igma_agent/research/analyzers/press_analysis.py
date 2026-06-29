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
)
from igma_agent.services.llm import LLMService

PRESS_SIGNAL_CATEGORIES = {"launch", "announcement", "product_update", "partnership", "event"}


class PressClaimModel(BaseModel):
    claim_text: str
    claim_category: ClaimCategory
    source_url: str
    page_type: str
    supporting_snippet: str
    confidence: ConfidenceLevel
    source_date: str | None = None
    theme_tags: list[str] = Field(default_factory=list)


class PressAnalysisResultModel(BaseModel):
    claims: list[PressClaimModel] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def analyze_press_documents(
    competitor: str,
    documents: list[CollectedDocument],
    llm_service: LLMService | None = None,
    request: ResearchRequest | None = None,
) -> tuple[list[Claim], list[str]]:
    notes: list[str] = []
    if not documents:
        notes.append("No press/news documents were provided to the analyzer.")
        return [], notes

    if llm_service is not None:
        try:
            parsed = llm_service.generate_structured(
                instructions=(
                    "You extract recent public-facing company changes from first-party press, newsroom, blog, "
                    "and release-note pages. Return only evidence-backed claims grounded in the provided documents."
                ),
                user_input=build_press_claim_extraction_prompt(
                    competitor=competitor,
                    documents=documents,
                    request=request,
                ),
                response_model=PressAnalysisResultModel,
            )
            return (
                [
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
                list(parsed.notes),
            )
        except Exception as exc:
            notes.append(f"Structured LLM extraction failed, used fallback analyzer instead: {exc}")

    claims: list[Claim] = []
    non_index_documents = [document for document in documents if document.page_type != "press-index"]
    if not non_index_documents:
        notes.append("Only press index pages were collected, so recent-change extraction is low confidence.")

    for document in non_index_documents or documents:
        snippet = _excerpt(document.content_text)
        category = _infer_press_category(document)
        tags = _keyword_tags(document.content_text, document.title)
        claim_text = _build_claim_text(competitor, document, category)
        claims.append(
            Claim(
                claim_text=claim_text,
                claim_category=category,
                source_url=document.final_url,
                page_type=document.page_type,
                supporting_snippet=snippet,
                confidence=_infer_confidence(document),
                source_date=document.metadata.get("published_at"),
                theme_tags=tags,
            )
        )

    return claims, notes


def build_press_claim_extraction_prompt(
    *,
    competitor: str,
    documents: list[CollectedDocument],
    request: ResearchRequest | None = None,
) -> str:
    document_blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        document_blocks.append(
            "\n".join(
                [
                    f"Document {index}",
                    f"URL: {document.final_url}",
                    f"Page type: {document.page_type}",
                    f"Title: {document.title}",
                    f"Published at: {document.metadata.get('published_at', 'unknown')}",
                    f"Source section: {document.metadata.get('source_section', 'unknown')}",
                    f"Text excerpt: {_excerpt(document.content_text, limit=1800)}",
                ]
            )
        )

    return "\n\n".join(
        [
            f"Competitor: {competitor}",
            f"Research goal: {request.research_goal if request else 'Understand recent launches, announcements, and public changes.'}",
            f"Focus areas: {', '.join(request.focus_areas) if request and request.focus_areas else 'recent changes'}",
            "Analyze the provided first-party press/news documents and extract evidence-backed recent-change claims.",
            "Prefer claims that explain what changed, launched, was announced, or was newly emphasized.",
            "Return a JSON object with `claims` and optional `notes`.",
            "Each claim must include: claim_text, claim_category, source_url, page_type, supporting_snippet, confidence, source_date, theme_tags.",
            "Allowed claim_category values: launch, announcement, product_update, partnership, event, messaging, differentiation, audience, proof_point.",
            "Allowed confidence values: low, medium, high.",
            "Do not infer private strategy. Base every claim only on the provided documents.",
            "Avoid duplicate claims.",
            "",
            "\n\n".join(document_blocks),
        ]
    )


def analyze_press_source(
    target: ResearchTarget,
    source_result: SourceResult,
    request: ResearchRequest,
    llm_service: LLMService | None = None,
) -> AnalyzedSourceResult:
    claims, notes = analyze_press_documents(
        competitor=target.competitor,
        documents=source_result.documents,
        llm_service=llm_service,
        request=request,
    )
    articles_analyzed = len([document for document in source_result.documents if document.page_type != "press-index"])
    combined_notes = [*source_result.notes, *notes]
    documents_used = summarize_documents_used(source_result)
    notable_gaps = _build_notable_gaps(source_result, claims, combined_notes, articles_analyzed=articles_analyzed)
    return AnalyzedSourceResult(
        source_name=source_result.source_name,
        collection_status=source_result.status,
        analyzed_at=utc_now(),
        summary=_build_summary(claims),
        claims=claims,
        key_findings=build_key_findings(claims),
        notable_gaps=notable_gaps,
        confidence=infer_overall_confidence(
            collection_status=source_result.status,
            claims=claims,
            documents=documents_used,
            notes=combined_notes,
        ),
        documents_used=documents_used,
        notes=combined_notes,
        metadata={
            "documents_collected": len(source_result.documents),
            "articles_analyzed": articles_analyzed,
            "coverage_level": source_result.metadata.get("coverage_level"),
            "coverage_reason": source_result.metadata.get("coverage_reason"),
        },
    )


def _build_claim_text(competitor: str, document: CollectedDocument, category: ClaimCategory) -> str:
    title = _clean_title(document.title)
    if category == "launch":
        return f"{competitor} launched or introduced '{title}'."
    if category == "product_update":
        return f"{competitor} published a product update titled '{title}'."
    if category == "partnership":
        return f"{competitor} announced a partnership in '{title}'."
    if category == "event":
        return f"{competitor} promoted an event or conference-related update in '{title}'."
    if category == "differentiation":
        return f"{competitor} used '{title}' to frame a differentiated company update."
    return f"{competitor} announced '{title}'."


def _infer_press_category(document: CollectedDocument) -> ClaimCategory:
    lowered = f"{document.title} {document.final_url} {document.content_text[:600]}".lower()
    if any(token in lowered for token in ("partner", "partnership", "alliance")):
        return "partnership"
    if any(token in lowered for token in ("event", "conference", "summit", "webinar")):
        return "event"
    if any(token in lowered for token in ("release note", "release notes", "product update", "changelog", "what's new")):
        return "product_update"
    if any(token in lowered for token in ("launch", "launched", "introducing", "introduces", "new product", "new feature")):
        return "launch"
    if any(token in lowered for token in ("announce", "announced", "announcement")):
        return "announcement"
    if any(token in lowered for token in ("expanded", "expands", "debut", "debuts")):
        return "launch"
    return "announcement"


def _infer_confidence(document: CollectedDocument) -> ConfidenceLevel:
    if document.page_type == "press-index":
        return "low"
    if document.metadata.get("published_at"):
        return "high"
    return "medium"


def _keyword_tags(text: str, title: str) -> list[str]:
    keyword_map = {
        "ai": ["ai"],
        "enterprise": ["enterprise"],
        "small business": ["smb"],
        "startup": ["startups"],
        "global": ["global"],
        "compliance": ["compliance"],
        "integration": ["integration"],
        "payroll": ["payroll"],
        "hr": ["hr"],
        "finance": ["finance"],
        "it": ["it"],
        "platform": ["platform"],
    }
    lowered = f"{title} {text}".lower()
    counts = Counter(tag for term, tags in keyword_map.items() if term in lowered for tag in tags)
    return [tag for tag, _ in counts.most_common(5)]


def _excerpt(text: str, limit: int = 320) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit]


def _clean_title(title: str) -> str:
    return " ".join(title.split())[:140]


def _build_summary(claims: list[Claim]) -> str:
    if not claims:
        return "Press/news analysis returned no recent-change claims."
    lead_category = claims[0].claim_category
    press_signal_count = len([claim for claim in claims if claim.claim_category in PRESS_SIGNAL_CATEGORIES])
    return f"Press/news analysis found {press_signal_count} recent-change claims led by {lead_category} signals."


def _build_notable_gaps(
    source_result: SourceResult,
    claims: list[Claim],
    notes: list[str],
    *,
    articles_analyzed: int,
) -> list[str]:
    gaps: list[str] = []
    if source_result.status != "success":
        gaps.append("Press/news collection did not complete successfully.")
    if not source_result.documents:
        gaps.append("No press/news documents were collected.")
    if articles_analyzed == 0:
        gaps.append("Only index-level press pages were available, so article coverage is thin.")
    if not claims:
        gaps.append("No evidence-backed recent-change claims were extracted from press/news.")
    if any("fallback" in note.lower() for note in notes):
        gaps.append("Press claims were produced by deterministic fallback analysis.")
    return gaps

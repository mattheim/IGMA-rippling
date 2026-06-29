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


class SocialClaimModel(BaseModel):
    claim_text: str
    claim_category: ClaimCategory
    source_url: str
    page_type: str
    supporting_snippet: str
    confidence: ConfidenceLevel
    source_date: str | None = None
    theme_tags: list[str] = Field(default_factory=list)


class SocialAnalysisResultModel(BaseModel):
    claims: list[SocialClaimModel] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def analyze_social_documents(
    competitor: str,
    documents: list[CollectedDocument],
    llm_service: LLMService | None = None,
    request: ResearchRequest | None = None,
) -> tuple[list[Claim], list[str]]:
    notes: list[str] = []
    if not documents:
        notes.append("No social/public-reaction documents were provided to the analyzer.")
        return [], notes

    if llm_service is not None:
        try:
            parsed = llm_service.generate_structured(
                instructions=(
                    "You analyze public competitor-owned social content and public market reaction. "
                    "Return only evidence-backed claims grounded in the provided documents."
                ),
                user_input=build_social_claim_extraction_prompt(
                    competitor=competitor,
                    documents=documents,
                    request=request,
                ),
                response_model=SocialAnalysisResultModel,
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
    for document in documents:
        signal_type = document.metadata.get("signal_type", "owned_social")
        category = _infer_social_category(document)
        tags = _keyword_tags(document.content_text, document.title, signal_type=signal_type)
        claims.append(
            Claim(
                claim_text=_build_claim_text(competitor, document, category, signal_type=signal_type),
                claim_category=category,
                source_url=document.final_url,
                page_type=document.page_type,
                supporting_snippet=_excerpt(document.content_text),
                confidence=_infer_confidence(document),
                source_date=document.metadata.get("posted_at"),
                theme_tags=tags,
            )
        )
    return claims, notes


def build_social_claim_extraction_prompt(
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
                    f"Platform: {document.metadata.get('platform', 'unknown')}",
                    f"Signal type: {document.metadata.get('signal_type', 'unknown')}",
                    f"Posted at: {document.metadata.get('posted_at', 'unknown')}",
                    f"Engagement count: {document.metadata.get('engagement_count', 'unknown')}",
                    f"Text excerpt: {_excerpt(document.content_text, limit=1800)}",
                ]
            )
        )

    return "\n\n".join(
        [
            f"Competitor: {competitor}",
            f"Research goal: {request.research_goal if request else 'Understand public content themes and reaction signals.'}",
            f"Focus areas: {', '.join(request.focus_areas) if request and request.focus_areas else 'social themes and public reaction'}",
            "Analyze the provided public social-channel and public-reaction documents.",
            "Extract evidence-backed claims about messaging themes, launches amplified on public channels, audience cues, public reaction, and content positioning.",
            "Return a JSON object with `claims` and optional `notes`.",
            "Each claim must include: claim_text, claim_category, source_url, page_type, supporting_snippet, confidence, source_date, theme_tags.",
            "Allowed claim_category values: messaging, audience, differentiation, announcement, launch, event, proof_point.",
            "Allowed confidence values: low, medium, high.",
            "Do not infer private strategy. Base every claim only on the provided documents.",
            "",
            "\n\n".join(document_blocks),
        ]
    )


def analyze_social_source(
    target: ResearchTarget,
    source_result: SourceResult,
    request: ResearchRequest,
    llm_service: LLMService | None = None,
) -> AnalyzedSourceResult:
    claims, notes = analyze_social_documents(
        competitor=target.competitor,
        documents=source_result.documents,
        llm_service=llm_service,
        request=request,
    )
    owned_count = len([document for document in source_result.documents if document.metadata.get("signal_type") == "owned_social"])
    reaction_count = len([document for document in source_result.documents if document.metadata.get("signal_type") == "public_reaction"])
    combined_notes = [*source_result.notes, *notes]
    documents_used = summarize_documents_used(source_result)
    notable_gaps = _build_notable_gaps(
        source_result,
        claims,
        combined_notes,
        owned_count=owned_count,
        reaction_count=reaction_count,
    )
    return AnalyzedSourceResult(
        source_name=source_result.source_name,
        collection_status=source_result.status,
        analyzed_at=utc_now(),
        summary=_build_summary(claims, owned_count=owned_count, reaction_count=reaction_count),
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
            "owned_social_documents": owned_count,
            "public_reaction_documents": reaction_count,
            "coverage_level": source_result.metadata.get("coverage_level"),
            "coverage_reason": source_result.metadata.get("coverage_reason"),
        },
    )


def _build_claim_text(
    competitor: str,
    document: CollectedDocument,
    category: ClaimCategory,
    *,
    signal_type: str,
) -> str:
    title = _clean_title(document.title)
    platform = document.metadata.get("platform", "public channel")
    if signal_type == "public_reaction":
        return f"Public discussion on {platform} frames {competitor} around '{title}'."
    if category == "launch":
        return f"{competitor} amplified a launch or introduction through {platform} content titled '{title}'."
    if category == "event":
        return f"{competitor} promoted an event or webinar through {platform} content titled '{title}'."
    if category == "audience":
        return f"{competitor} appears to target a distinct audience segment in {platform} content titled '{title}'."
    return f"{competitor} emphasized a messaging theme on {platform} content titled '{title}'."


def _infer_social_category(document: CollectedDocument) -> ClaimCategory:
    lowered = f"{document.title} {document.final_url} {document.content_text[:600]}".lower()
    if document.metadata.get("signal_type") == "public_reaction":
        if any(token in lowered for token in ("compare", "vs", "alternative", "switch")):
            return "differentiation"
        return "messaging"
    if any(token in lowered for token in ("event", "webinar", "conference", "summit", "podcast")):
        return "event"
    if any(token in lowered for token in ("launch", "launched", "introducing", "announcement", "new feature", "new product")):
        return "launch"
    if any(token in lowered for token in ("small business", "smb", "startup", "enterprise", "hr team", "finance team")):
        return "audience"
    return "messaging"


def _infer_confidence(document: CollectedDocument) -> ConfidenceLevel:
    if document.metadata.get("signal_type") == "public_reaction":
        engagement = document.metadata.get("engagement_count", 0)
        if isinstance(engagement, int) and engagement >= 20:
            return "medium"
        return "low"
    if document.metadata.get("posted_at"):
        return "high"
    return "medium"


def _keyword_tags(text: str, title: str, *, signal_type: str) -> list[str]:
    keyword_map = {
        "ai": ["ai"],
        "enterprise": ["enterprise"],
        "small business": ["smb"],
        "startup": ["startups"],
        "compliance": ["compliance"],
        "automation": ["automation"],
        "payroll": ["payroll"],
        "hr": ["hr"],
        "finance": ["finance"],
        "webinar": ["event"],
        "conference": ["event"],
        "youtube": ["owned-channel"],
        "reddit": ["public-reaction"],
        "love": ["positive-reaction"],
        "hate": ["negative-reaction"],
        "confusing": ["confusion"],
        "expensive": ["pricing-pushback"],
    }
    lowered = f"{title} {text}".lower()
    counts = Counter(tag for term, tags in keyword_map.items() if term in lowered for tag in tags)
    if signal_type == "public_reaction":
        counts["public-reaction"] += 1
    else:
        counts["owned-social"] += 1
    return [tag for tag, _ in counts.most_common(5)]


def _excerpt(text: str, limit: int = 320) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit]


def _clean_title(title: str) -> str:
    return " ".join(title.split())[:140]


def _build_summary(claims: list[Claim], *, owned_count: int, reaction_count: int) -> str:
    if not claims:
        return "Social analysis returned no messaging or reaction claims."
    return (
        f"Social analysis found {len(claims)} claims across {owned_count} owned-social and "
        f"{reaction_count} public-reaction documents."
    )


def _build_notable_gaps(
    source_result: SourceResult,
    claims: list[Claim],
    notes: list[str],
    *,
    owned_count: int,
    reaction_count: int,
) -> list[str]:
    gaps: list[str] = []
    if source_result.status != "success":
        gaps.append("Social collection did not complete successfully.")
    if not source_result.documents:
        gaps.append("No social or public-reaction documents were collected.")
    if owned_count == 0:
        gaps.append("Competitor-owned social coverage is missing.")
    if reaction_count == 0:
        gaps.append("Public reaction coverage is missing.")
    if not claims:
        gaps.append("No evidence-backed social or reaction claims were extracted.")
    if any("fallback" in note.lower() for note in notes):
        gaps.append("Social claims were produced by deterministic fallback analysis.")
    return gaps

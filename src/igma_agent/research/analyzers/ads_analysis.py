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


class AdsClaimModel(BaseModel):
    claim_text: str
    claim_category: ClaimCategory
    source_url: str
    page_type: str
    supporting_snippet: str
    confidence: ConfidenceLevel
    source_date: str | None = None
    theme_tags: list[str] = Field(default_factory=list)


class AdsAnalysisResultModel(BaseModel):
    claims: list[AdsClaimModel] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def analyze_ads_documents(
    competitor: str,
    documents: list[CollectedDocument],
    llm_service: LLMService | None = None,
    request: ResearchRequest | None = None,
) -> tuple[list[Claim], list[str]]:
    notes: list[str] = []
    if not documents:
        notes.append("No paid-ad documents were provided to the analyzer.")
        return [], notes

    if llm_service is not None:
        try:
            parsed = llm_service.generate_structured(
                instructions=(
                    "You analyze public paid-ad creative and messaging from official ad transparency surfaces. "
                    "Return only evidence-backed claims grounded in the provided ad documents."
                ),
                user_input=build_ads_claim_extraction_prompt(
                    competitor=competitor,
                    documents=documents,
                    request=request,
                ),
                response_model=AdsAnalysisResultModel,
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
        claims.append(_claim_from_document(competitor, document))
    return claims, notes


def build_ads_claim_extraction_prompt(
    *,
    competitor: str,
    documents: list[CollectedDocument],
    request: ResearchRequest | None = None,
) -> str:
    blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Document {index}",
                    f"URL: {document.final_url}",
                    f"Page type: {document.page_type}",
                    f"Title: {document.title}",
                    f"Platform: {document.metadata.get('platform', 'unknown')}",
                    f"CTA: {document.metadata.get('cta_text', 'unknown')}",
                    f"Landing page: {document.metadata.get('landing_page', 'unknown')}",
                    f"First seen: {document.metadata.get('first_seen', 'unknown')}",
                    f"Last seen: {document.metadata.get('last_seen', 'unknown')}",
                    f"Text excerpt: {_excerpt(document.content_text, limit=1800)}",
                ]
            )
        )

    return "\n\n".join(
        [
            f"Competitor: {competitor}",
            f"Research goal: {request.research_goal if request else 'Understand paid ad creative and messaging.'}",
            f"Focus areas: {', '.join(request.focus_areas) if request and request.focus_areas else 'paid ads'}",
            "Analyze the provided public paid-ad documents.",
            "Extract evidence-backed claims about messaging angles, audience cues, pricing or offer language, CTAs, differentiation, and proof points.",
            "Return a JSON object with `claims` and optional `notes`.",
            "Each claim must include: claim_text, claim_category, source_url, page_type, supporting_snippet, confidence, source_date, theme_tags.",
            "Allowed claim_category values: messaging, audience, differentiation, proof_point, pricing, announcement.",
            "Allowed confidence values: low, medium, high.",
            "Do not infer targeting settings or private campaign strategy. Base every claim only on the provided documents.",
            "",
            "\n\n".join(blocks),
        ]
    )


def analyze_ads_source(
    target: ResearchTarget,
    source_result: SourceResult,
    request: ResearchRequest,
    llm_service: LLMService | None = None,
) -> AnalyzedSourceResult:
    claims, notes = analyze_ads_documents(
        competitor=target.competitor,
        documents=source_result.documents,
        llm_service=llm_service,
        request=request,
    )
    platform_counts = Counter(document.metadata.get("platform", "unknown") for document in source_result.documents)
    combined_notes = [*source_result.notes, *notes]
    documents_used = summarize_documents_used(source_result)
    notable_gaps = _build_notable_gaps(source_result, claims, combined_notes, platform_counts=platform_counts)
    return AnalyzedSourceResult(
        source_name=source_result.source_name,
        collection_status=source_result.status,
        analyzed_at=utc_now(),
        summary=_build_summary(claims, platform_counts),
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
            "platform_counts": dict(platform_counts),
            "coverage_level": source_result.metadata.get("coverage_level"),
            "coverage_reason": source_result.metadata.get("coverage_reason"),
        },
    )


def _claim_from_document(competitor: str, document: CollectedDocument) -> Claim:
    category = _infer_ads_category(document)
    platform = document.metadata.get("platform", "ad library")
    headline = document.metadata.get("creative_headline") or document.title
    cta = document.metadata.get("cta_text")
    body = document.metadata.get("creative_description") or document.content_text
    text = _excerpt(" ".join(part for part in (headline, body, cta) if part), limit=260)

    if category == "pricing":
        claim_text = f"{competitor} uses paid creative on {platform} to push pricing or promotional language around '{headline}'."
    elif category == "audience":
        claim_text = f"{competitor} appears to target a distinct audience in paid creative on {platform} with '{headline}'."
    elif category == "differentiation":
        claim_text = f"{competitor} frames differentiated value in paid creative on {platform} with '{headline}'."
    elif category == "proof_point":
        claim_text = f"{competitor} uses paid creative on {platform} to reinforce a proof point or credibility cue in '{headline}'."
    else:
        claim_text = f"{competitor} emphasizes a paid messaging angle on {platform} with '{headline}'."

    return Claim(
        claim_text=claim_text,
        claim_category=category,
        source_url=document.final_url,
        page_type=document.page_type,
        supporting_snippet=text,
        confidence=_infer_confidence(document),
        source_date=document.metadata.get("last_seen") or document.metadata.get("first_seen"),
        theme_tags=_theme_tags(document),
    )


def _infer_ads_category(document: CollectedDocument) -> ClaimCategory:
    text = " ".join(
        str(part)
        for part in (
            document.title,
            document.content_text,
            document.metadata.get("creative_description", ""),
            document.metadata.get("cta_text", ""),
        )
    ).lower()
    if any(token in text for token in ("pricing", "free", "$", "discount", "save", "trial")):
        return "pricing"
    if any(token in text for token in ("small business", "startup", "enterprise", "hr team", "finance team", "it team")):
        return "audience"
    if any(token in text for token in ("switch", "replace", "all-in-one", "unified", "better than", "single system")):
        return "differentiation"
    if any(token in text for token in ("trusted", "customers", "companies", "compliance", "secure", "rated")):
        return "proof_point"
    return "messaging"


def _infer_confidence(document: CollectedDocument) -> ConfidenceLevel:
    if document.page_type == "ad-creative":
        if document.metadata.get("cta_text") and document.metadata.get("creative_description"):
            return "high"
        return "medium"
    return "low"


def _theme_tags(document: CollectedDocument) -> list[str]:
    tags = list(document.metadata.get("theme_tags", []))
    cta = str(document.metadata.get("cta_text", "")).lower()
    if cta:
        normalized_cta = cta.replace(" ", "-")
        if normalized_cta not in tags:
            tags.append(normalized_cta)
    return tags[:6]


def _excerpt(text: str, limit: int = 320) -> str:
    return " ".join(text.split())[:limit]


def _build_summary(claims: list[Claim], platform_counts: Counter[str]) -> str:
    if not claims:
        return "Paid ads analysis returned no messaging claims."
    lead_category = claims[0].claim_category
    coverage = ", ".join(f"{platform}={count}" for platform, count in sorted(platform_counts.items()))
    return f"Paid ads analysis found {len(claims)} claims led by {lead_category} signals across {coverage}."


def _build_notable_gaps(
    source_result: SourceResult,
    claims: list[Claim],
    notes: list[str],
    *,
    platform_counts: Counter[str],
) -> list[str]:
    gaps: list[str] = []
    if source_result.status != "success":
        gaps.append("Paid ads collection did not complete successfully.")
    if not source_result.documents:
        gaps.append("No public paid-ad documents were collected.")
    if not platform_counts:
        gaps.append("No ad-library platform coverage was captured.")
    if not claims:
        gaps.append("No evidence-backed paid-ad claims were extracted.")
    if any("fallback" in note.lower() for note in notes):
        gaps.append("Paid-ad claims were produced by deterministic fallback analysis.")
    return gaps

from __future__ import annotations

from collections import Counter
from typing import Any

from igma_agent.research.models import Claim, CompetitorBriefState

RECENT_CHANGE_CATEGORIES = {"launch", "announcement", "product_update", "partnership", "event"}


def render_markdown_brief(state: CompetitorBriefState) -> str:
    payload = build_export_payload(state)
    overview = payload["overview"]
    sections = payload["sections"]

    lines = [
        f"# Competitive Brief: {state.competitor or 'Unknown competitor'}",
        "",
        f"- Domain: {state.domain or 'not captured'}",
        f"- Last updated: {state.latest_completed_at or state.updated_at}",
        f"- Research goals explored: {', '.join(state.research_goals) if state.research_goals else 'none yet'}",
        f"- Focus areas covered: {', '.join(state.focus_areas) if state.focus_areas else 'none yet'}",
        f"- Sources used: {', '.join(overview['sources_used']) if overview['sources_used'] else 'none'}",
        "",
        "## Executive Summary",
        "",
        overview["executive_summary"],
        "",
        "## Source Reliability",
        "",
    ]
    lines.extend(_render_source_reliability(payload["source_summaries"]))
    lines.extend(
        [
            "",
            "## Messaging Angles And Themes",
            "",
            f"Top recurring themes: {', '.join(overview['top_theme_tags']) if overview['top_theme_tags'] else 'No clear repeated themes yet.'}",
            "",
        ]
    )
    lines.extend(_render_claim_bullets(sections["messaging_angles_and_themes"], empty_message="No messaging claims collected yet."))
    lines.extend(
        [
            "",
            "## Product Positioning",
            "",
        ]
    )
    lines.extend(_render_claim_bullets(sections["product_positioning"], empty_message="No positioning claims collected yet."))
    lines.extend(
        [
            "",
            "## Recent Changes",
            "",
        ]
    )
    lines.extend(_render_claim_bullets(sections["recent_changes"], empty_message="No recent-change evidence collected yet."))
    lines.extend(
        [
            "",
            "## Cross-Source Synthesis",
            "",
        ]
    )
    lines.extend(_render_synthesis(payload["synthesis"]))
    lines.extend(
        [
            "",
            "## Relevance To Rippling",
            "",
        ]
    )
    lines.extend(_render_rippling_relevance(sections["relevance_to_rippling"]))
    lines.extend(
        [
            "",
            "## Evidence Register",
            "",
        ]
    )
    lines.extend(_render_evidence(payload["evidence_references"]))
    if payload["limitations"]:
        lines.extend(["", "## Limitations", ""])
        lines.extend(_render_text_bullets(payload["limitations"], empty_message=""))

    return "\n".join(line for line in lines if line != "").replace("\n##", "\n\n##").strip() + "\n"


def build_export_payload(state: CompetitorBriefState) -> dict[str, Any]:
    messaging_claims = _claims_by_category(state.claims, {"messaging", "proof_point"})
    positioning_claims = _claims_by_category(state.claims, {"positioning", "audience", "differentiation"})
    pricing_claims = _claims_by_category(state.claims, {"pricing"})
    recent_claims = _recent_change_claims(state.claims)
    top_theme_tags = _top_theme_tags(state.claims, limit=8)
    limitations = _collect_limitations(state)
    sources_used = sorted({summary.get("source_name", "unknown") for summary in state.source_summaries})
    rippling_relevance = _build_rippling_relevance(
        positioning_claims=positioning_claims,
        pricing_claims=pricing_claims,
        messaging_claims=messaging_claims,
        recent_claims=recent_claims,
        synthesis=state.synthesis.to_dict() if state.synthesis else None,
    )

    return {
        "competitor": state.competitor,
        "domain": state.domain,
        "generated_at": state.latest_completed_at or state.updated_at,
        "research_goals": list(state.research_goals),
        "focus_areas": list(state.focus_areas),
        "overview": {
            "sources_used": sources_used,
            "top_theme_tags": top_theme_tags,
            "executive_summary": _build_executive_summary(
                competitor=state.competitor,
                source_summaries=state.source_summaries,
                synthesis_summary=state.synthesis.summary if state.synthesis else None,
                claim_count=len(state.claims),
            ),
        },
        "source_summaries": [_normalize_source_summary(summary) for summary in state.source_summaries],
        "blocked_or_limited_sources": [
            _normalize_source_summary(summary)
            for summary in state.source_summaries
            if summary.get("collection_status") != "success" or summary.get("coverage_level") == "limited"
        ],
        "sections": {
            "messaging_angles_and_themes": [_claim_export(claim) for claim in messaging_claims[:6]],
            "product_positioning": [_claim_export(claim) for claim in positioning_claims[:6]],
            "recent_changes": [_claim_export(claim) for claim in recent_claims[:5]],
            "rippling_opportunities": rippling_relevance["campaign_angles_to_exploit"],
            "relevance_to_rippling": rippling_relevance,
        },
        "synthesis": state.synthesis.to_dict() if state.synthesis else None,
        "evidence_references": [_claim_export(claim) for claim in state.claims],
        "limitations": limitations,
    }


def _build_executive_summary(
    *,
    competitor: str | None,
    source_summaries: list[dict[str, Any]],
    synthesis_summary: str | None,
    claim_count: int,
) -> str:
    target = competitor or "This competitor"
    successful_sources = [
        summary.get("source_name", "unknown")
        for summary in source_summaries
        if summary.get("collection_status") == "success"
    ]
    source_phrase = ", ".join(successful_sources) if successful_sources else "no successful sources yet"
    if synthesis_summary:
        return (
            f"{target} currently has {claim_count} evidence-backed claims collected across {source_phrase}. "
            f"{synthesis_summary}"
        )
    return f"{target} currently has {claim_count} evidence-backed claims collected across {source_phrase}."


def _normalize_source_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_name": summary.get("source_name"),
        "collection_status": summary.get("collection_status"),
        "coverage_level": summary.get("coverage_level"),
        "confidence": summary.get("confidence"),
        "summary": summary.get("summary"),
        "key_findings": list(summary.get("key_findings", [])),
        "notable_gaps": list(summary.get("notable_gaps", [])),
        "documents_used": list(summary.get("documents_used", [])),
        "notes": list(summary.get("notes", [])),
        "claim_count": summary.get("claim_count", 0),
    }


def _claim_export(claim: Claim) -> dict[str, Any]:
    return {
        "claim_text": claim.claim_text,
        "claim_category": claim.claim_category,
        "source_url": claim.source_url,
        "page_type": claim.page_type,
        "supporting_snippet": claim.supporting_snippet,
        "confidence": claim.confidence,
        "source_date": claim.source_date,
        "theme_tags": list(claim.theme_tags),
    }


def _claims_by_category(claims: list[Claim], categories: set[str]) -> list[Claim]:
    return [claim for claim in claims if claim.claim_category in categories]


def _recent_change_claims(claims: list[Claim]) -> list[Claim]:
    recent_claims = [claim for claim in claims if claim.claim_category in RECENT_CHANGE_CATEGORIES]
    return sorted(
        recent_claims,
        key=lambda claim: (claim.source_date or "", claim.source_url),
        reverse=True,
    )


def _render_source_reliability(source_summaries: list[dict[str, Any]]) -> list[str]:
    if not source_summaries:
        return ["- No source summaries exist yet."]
    lines: list[str] = []
    for summary in source_summaries[-6:]:
        source_name = summary.get("source_name", "unknown")
        status = summary.get("collection_status", "unknown")
        coverage_level = summary.get("coverage_level", "unknown")
        confidence = summary.get("confidence", "unknown")
        line = f"- {source_name}: status={status}, coverage={coverage_level}, confidence={confidence}"
        if summary.get("summary"):
            line += f" | {summary['summary']}"
        lines.append(line)
    return lines


def _render_claim_bullets(claims: list[dict[str, Any]], *, empty_message: str) -> list[str]:
    if not claims:
        return [empty_message]
    lines: list[str] = []
    for claim in claims:
        prefix = f"{claim['source_date']} - " if claim.get("source_date") else ""
        lines.append(f"- {prefix}{claim['claim_text']} ({claim['page_type']}, {claim['source_url']})")
    return lines


def _render_text_bullets(items: list[str], *, empty_message: str) -> list[str]:
    if not items:
        return [empty_message] if empty_message else []
    return [f"- {item}" for item in items]


def _render_synthesis(synthesis: dict[str, Any] | None) -> list[str]:
    if synthesis is None:
        return ["No cross-source synthesis is available yet."]

    lines = [synthesis["summary"]]
    if synthesis.get("reinforcing_signals"):
        lines.append("")
        lines.append("Reinforcing signals:")
        lines.extend(f"- {signal}" for signal in synthesis["reinforcing_signals"][:4])
    if synthesis.get("contradictory_signals"):
        lines.append("")
        lines.append("Contradictory signals:")
        lines.extend(f"- {signal}" for signal in synthesis["contradictory_signals"][:4])
    if synthesis.get("missing_signals"):
        lines.append("")
        lines.append("Missing signals:")
        lines.extend(f"- {signal}" for signal in synthesis["missing_signals"][:4])
    if synthesis.get("next_questions"):
        lines.append("")
        lines.append("Recommended follow-up questions:")
        lines.extend(f"- {question}" for question in synthesis["next_questions"][:3])
    return lines


def _build_rippling_relevance(
    positioning_claims: list[Claim],
    pricing_claims: list[Claim],
    messaging_claims: list[Claim],
    recent_claims: list[Claim],
    synthesis: dict[str, Any] | None,
) -> dict[str, list[str] | str]:
    strategic_takeaways: list[str] = []
    positioning_gaps: list[str] = []
    campaign_angles_to_exploit: list[str] = []
    watchouts: list[str] = []
    tags = _top_theme_tags(positioning_claims + messaging_claims + pricing_claims, limit=10)

    if any(tag in tags for tag in ("smb", "startups", "solopreneurs")):
        strategic_takeaways.append(
            "The competitor appears to lean heavily on SMB or startup simplicity, which suggests a narrower public story than Rippling’s broader system narrative."
        )
        positioning_gaps.append(
            "They may be under-emphasizing operational depth beyond payroll and HR basics, creating room for Rippling to own the scale, control, and cross-functional story."
        )
        campaign_angles_to_exploit.append(
            "Test campaigns that contrast lightweight SMB simplicity with Rippling’s broader HR, IT, and Finance system leverage."
        )
    if any(tag in tags for tag in ("pricing", "transparency", "value")):
        strategic_takeaways.append(
            "The competitor uses transparent-pricing or value language as part of its public pitch, which means pricing is part of the marketing story, not just a checkout detail."
        )
        positioning_gaps.append(
            "A pricing-led narrative can leave room for Rippling to reframe the comparison around total platform leverage, workflow consolidation, and strategic ROI."
        )
        campaign_angles_to_exploit.append(
            "Avoid fighting on sticker price alone; position Rippling around broader operational value and platform consolidation."
        )
    if any(tag in tags for tag in ("simplicity", "payroll", "benefits")):
        strategic_takeaways.append(
            "The public narrative appears to emphasize ease, payroll, and benefits convenience, which is a useful signal about what they believe wins top-of-funnel attention."
        )
        campaign_angles_to_exploit.append(
            "Use campaign language that acknowledges ease but pushes the conversation toward a more complete operating system across HR, IT, and Finance."
        )
    if any(tag in tags for tag in ("enterprise", "global", "compliance")):
        watchouts.append(
            "Do not assume the competitor is purely SMB-focused if enterprise, global, or compliance themes recur across sources."
        )
        campaign_angles_to_exploit.append(
            "If they are stretching toward enterprise or global credibility, Rippling should answer with stronger proof depth instead of generic all-in-one messaging."
        )

    if recent_claims:
        strategic_takeaways.append(
            "Recent public changes are visible enough to suggest the competitor is still evolving its narrative, which creates opportunities to react quickly with counter-positioning."
        )
    elif synthesis and any("Recent-change" in signal or "recent-change" in signal.lower() for signal in synthesis.get("missing_signals", [])):
        positioning_gaps.append(
            "Their recent-change story is not clearly visible in public materials, which can make their narrative feel less current than Rippling’s."
        )
        campaign_angles_to_exploit.append(
            "Rippling can out-message them with fresher launch framing, clearer roadmap-adjacent value communication, and more visible momentum."
        )

    if synthesis:
        contradictory_signals = synthesis.get("contradictory_signals", [])
        reinforcing_signals = synthesis.get("reinforcing_signals", [])
        missing_signals = synthesis.get("missing_signals", [])
        if contradictory_signals:
            strategic_takeaways.append(
                "Cross-source contradictions suggest the competitor’s public story may not be landing consistently across channels."
            )
            campaign_angles_to_exploit.append(
                "Use comparison messaging that exploits the gap between what the competitor says about itself and how the market appears to react."
            )
        if any("Ads coverage is missing" in signal for signal in missing_signals):
            positioning_gaps.append(
                "Paid-message visibility appears weak or incomplete, which may indicate a less differentiated public acquisition narrative."
            )
        if any("Proof Point" in signal or "Differentiation" in signal for signal in reinforcing_signals):
            watchouts.append(
                "The competitor does appear to reinforce some differentiation or proof signals across channels, so weak generic attacks may not be persuasive."
            )

    if not strategic_takeaways:
        strategic_takeaways.append(
            "Current evidence is still narrow, so any Rippling-specific recommendation should be treated as provisional rather than definitive."
        )
    if not positioning_gaps:
        positioning_gaps.append(
            "No sharp positioning gap is obvious yet; additional source depth would likely improve the Rippling angle."
        )
    if not campaign_angles_to_exploit:
        campaign_angles_to_exploit.append(
            "Gather more evidence before committing to a hard comparative campaign angle."
        )
    if not watchouts:
        watchouts.append(
            "Treat the current recommendation set as directional if source coverage is still limited."
        )

    return {
        "summary": "How the competitive evidence should influence Rippling’s marketing response.",
        "strategic_takeaways": _dedupe_strings(strategic_takeaways),
        "positioning_gaps": _dedupe_strings(positioning_gaps),
        "campaign_angles_to_exploit": _dedupe_strings(campaign_angles_to_exploit),
        "watchouts": _dedupe_strings(watchouts),
    }


def _render_evidence(claims: list[dict[str, Any]]) -> list[str]:
    if not claims:
        return ["- No claims collected yet."]
    lines: list[str] = []
    for claim in claims[:16]:
        prefix = f"{claim['source_date']} - " if claim.get("source_date") else ""
        lines.append(
            f"- [{claim['claim_category']} | {claim['confidence']}] {prefix}{claim['claim_text']} :: {claim['source_url']}"
        )
        if claim.get("supporting_snippet"):
            lines.append(f"  Evidence: {claim['supporting_snippet'][:220]}")
    return lines


def _top_theme_tags(claims: list[Claim], *, limit: int) -> list[str]:
    counts = Counter(tag for claim in claims for tag in claim.theme_tags)
    return [tag for tag, _ in counts.most_common(limit)]


def _render_rippling_relevance(section: dict[str, Any]) -> list[str]:
    lines = [section.get("summary", "")]
    for title, key in (
        ("Strategic takeaways", "strategic_takeaways"),
        ("Positioning gaps", "positioning_gaps"),
        ("Campaign angles to exploit", "campaign_angles_to_exploit"),
        ("Watchouts", "watchouts"),
    ):
        values = section.get(key, [])
        if not values:
            continue
        lines.append("")
        lines.append(f"{title}:")
        lines.extend(f"- {value}" for value in values[:4])
    return [line for line in lines if line != ""]


def _collect_limitations(state: CompetitorBriefState) -> list[str]:
    limitations: list[str] = []
    for note in state.notes:
        if note not in limitations:
            limitations.append(note)
    for summary in state.source_summaries:
        coverage_level = summary.get("coverage_level")
        source_name = summary.get("source_name", "unknown")
        if coverage_level == "limited":
            limitation = f"{source_name.title()} coverage is limited and should not be treated as strong evidence."
            if limitation not in limitations:
                limitations.append(limitation)
        for gap in summary.get("notable_gaps", []):
            if gap not in limitations:
                limitations.append(gap)
        if summary.get("collection_status") in {"blocked", "unavailable", "error", "empty"}:
            limitation = f"{source_name.title()} was {summary.get('collection_status')} during at least one run."
            if limitation not in limitations:
                limitations.append(limitation)
    return limitations


def _dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped

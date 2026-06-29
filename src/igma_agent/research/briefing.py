from __future__ import annotations

from collections import Counter

from igma_agent.research.models import Claim, CompetitorBriefState

RECENT_CHANGE_CATEGORIES = {"launch", "announcement", "product_update", "partnership", "event"}


def render_markdown_brief(state: CompetitorBriefState) -> str:
    messaging_claims = _claims_by_category(state.claims, {"messaging", "proof_point"})
    positioning_claims = _claims_by_category(state.claims, {"positioning", "audience", "differentiation"})
    pricing_claims = _claims_by_category(state.claims, {"pricing"})
    evidence_lines = _render_evidence(state.claims)
    source_names = ", ".join(sorted({summary["source_name"] for summary in state.source_summaries})) or "none"
    top_themes = ", ".join(_top_theme_tags(state.claims, limit=6)) or "No clear repeated themes yet."

    lines = [
        f"# Competitive Brief: {state.competitor or 'Unknown competitor'}",
        "",
        f"- Domain: {state.domain or 'not captured'}",
        f"- Sources used: {source_names}",
        f"- Last updated: {state.latest_completed_at or state.updated_at}",
        "",
    ]
    lines.extend(_render_source_snapshot(state))
    lines.extend(
        [
            "",
        "## Messaging Angles And Themes",
        "",
        f"Top recurring themes: {top_themes}",
        "",
        ]
    )
    lines.extend(_render_claim_bullets(messaging_claims, empty_message="No messaging claims collected yet."))

    lines.extend(
        [
            "",
            "## Product Positioning",
            "",
        ]
    )
    lines.extend(
        _render_claim_bullets(positioning_claims, empty_message="No positioning claims collected yet.")
    )

    lines.extend(
        [
            "",
            "## Recent Changes",
            "",
        ]
    )
    lines.extend(_render_recent_changes(state))

    lines.extend(
        [
            "",
            "## Cross-Source Synthesis",
            "",
        ]
    )
    lines.extend(_render_synthesis(state))

    lines.extend(
        [
            "",
            "## Opportunities For Rippling",
            "",
        ]
    )
    lines.extend(_render_rippling_opportunities(positioning_claims, pricing_claims, messaging_claims))

    lines.extend(
        [
            "",
            "## Evidence And Notes",
            "",
        ]
    )
    lines.extend(evidence_lines)

    limitations = _collect_limitations(state)
    if limitations:
        lines.extend(["", "## Limitations", ""])
        lines.extend([f"- {note}" for note in limitations])

    return "\n".join(lines).strip() + "\n"


def _claims_by_category(claims: list[Claim], categories: set[str]) -> list[Claim]:
    return [claim for claim in claims if claim.claim_category in categories]


def _render_claim_bullets(claims: list[Claim], *, empty_message: str) -> list[str]:
    if not claims:
        return [empty_message]
    return [f"- {claim.claim_text} ({claim.page_type}, {claim.source_url})" for claim in claims[:6]]


def _render_recent_changes(state: CompetitorBriefState) -> list[str]:
    recent_claims = [
        claim for claim in state.claims if claim.claim_category in RECENT_CHANGE_CATEGORIES
    ]
    if recent_claims:
        sorted_claims = sorted(
            recent_claims,
            key=lambda claim: (claim.source_date or "", claim.source_url),
            reverse=True,
        )
        return [
            f"- {_format_source_date(claim.source_date)}{claim.claim_text} ({claim.source_url})"
            for claim in sorted_claims[:5]
        ]
    return [
        "- No recent-change signal has been collected beyond current website messaging.",
        "- Press/news did not yield strong recent-change signals yet.",
    ]


def _render_source_snapshot(state: CompetitorBriefState) -> list[str]:
    if not state.source_summaries:
        return []
    lines = ["## Source Snapshot", ""]
    for summary in state.source_summaries[-4:]:
        source_name = summary.get("source_name", "unknown")
        status = summary.get("collection_status", "unknown")
        confidence = summary.get("confidence", "unknown")
        coverage_level = summary.get("coverage_level", "unknown")
        lines.append(f"- {source_name}: status={status}, coverage={coverage_level}, confidence={confidence}")
    return lines


def _render_synthesis(state: CompetitorBriefState) -> list[str]:
    if state.synthesis is None:
        return ["No cross-source synthesis is available yet."]

    lines = [state.synthesis.summary]
    if state.synthesis.reinforcing_signals:
        lines.append("")
        lines.append("Reinforcing signals:")
        lines.extend(f"- {signal}" for signal in state.synthesis.reinforcing_signals[:4])
    if state.synthesis.contradictory_signals:
        lines.append("")
        lines.append("Contradictory signals:")
        lines.extend(f"- {signal}" for signal in state.synthesis.contradictory_signals[:4])
    if state.synthesis.missing_signals:
        lines.append("")
        lines.append("Missing signals:")
        lines.extend(f"- {signal}" for signal in state.synthesis.missing_signals[:4])
    return lines


def _render_rippling_opportunities(
    positioning_claims: list[Claim],
    pricing_claims: list[Claim],
    messaging_claims: list[Claim],
) -> list[str]:
    opportunities: list[str] = []
    tags = _top_theme_tags(positioning_claims + messaging_claims + pricing_claims, limit=10)

    if any(tag in tags for tag in ("smb", "startups", "solopreneurs")):
        opportunities.append(
            "- Their messaging appears concentrated on SMB or startup simplicity. Rippling can test broader scale and cross-functional depth messaging against that narrower frame."
        )
    if any(tag in tags for tag in ("pricing", "transparency", "value")):
        opportunities.append(
            "- They lean on transparent pricing language. Rippling can counter on total platform leverage, not just sticker-price simplicity."
        )
    if any(tag in tags for tag in ("simplicity", "payroll", "benefits")):
        opportunities.append(
            "- They emphasize ease and operational convenience. Rippling can contrast with a more complete system-of-record story across HR, IT, and Finance."
        )
    if not opportunities:
        opportunities.append(
            "- Current evidence is still too narrow for a strong Rippling-specific angle; collect more source diversity before making a sharper competitive recommendation."
        )
    return opportunities


def _render_evidence(claims: list[Claim]) -> list[str]:
    if not claims:
        return ["- No claims collected yet."]
    lines: list[str] = []
    for claim in claims[:12]:
        lines.append(
            f"- [{claim.claim_category} | {claim.confidence}] {_format_source_date(claim.source_date)}{claim.claim_text} :: {claim.source_url}"
        )
    return lines


def _top_theme_tags(claims: list[Claim], *, limit: int) -> list[str]:
    counts = Counter(tag for claim in claims for tag in claim.theme_tags)
    return [tag for tag, _ in counts.most_common(limit)]


def _format_source_date(value: str | None) -> str:
    return f"{value} - " if value else ""


def _collect_limitations(state: CompetitorBriefState) -> list[str]:
    limitations: list[str] = []
    for note in state.notes:
        if note not in limitations:
            limitations.append(note)
    for summary in state.source_summaries[-4:]:
        for gap in summary.get("notable_gaps", []):
            if gap not in limitations:
                limitations.append(gap)
    return limitations

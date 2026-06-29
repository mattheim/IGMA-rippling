from __future__ import annotations

from collections import Counter, defaultdict

from igma_agent.models import utc_now
from igma_agent.research.models import BriefSynthesis, Claim, CompetitorBriefState

CORE_SOURCE_NAMES = ("website", "press", "social", "ads")
RECENT_CHANGE_CATEGORIES = {"launch", "announcement", "product_update", "partnership", "event"}


def synthesize_brief_state(state: CompetitorBriefState) -> BriefSynthesis:
    coverage = _latest_source_statuses(state)
    reinforcing = _reinforcing_signals(state.claims)
    contradictory = _contradictory_signals(state.claims)
    missing = _missing_signals(state, coverage)
    next_questions = _next_questions(coverage, contradictory, missing)

    coverage_count = sum(1 for status in coverage.values() if status in {"success", "limited"})
    summary = (
        f"Cross-source synthesis found {len(reinforcing)} reinforcing signals, "
        f"{len(contradictory)} contradictory signals, and {len(missing)} missing signals "
        f"across {coverage_count} successful source(s)."
    )

    return BriefSynthesis(
        synthesized_at=utc_now(),
        summary=summary,
        reinforcing_signals=reinforcing[:5],
        contradictory_signals=contradictory[:5],
        missing_signals=missing[:5],
        next_questions=next_questions[:3],
        source_coverage=coverage,
    )


def _latest_source_statuses(state: CompetitorBriefState) -> dict[str, str]:
    latest_statuses: dict[str, str] = {}
    for summary in state.source_summaries:
        source_name = summary.get("source_name")
        status = summary.get("collection_status")
        coverage_level = summary.get("coverage_level")
        if source_name and status:
            if status == "success" and coverage_level == "limited":
                latest_statuses[source_name] = "limited"
            else:
                latest_statuses[source_name] = status
    return latest_statuses


def _reinforcing_signals(claims: list[Claim]) -> list[str]:
    signals: list[str] = []

    category_surfaces: dict[str, set[str]] = defaultdict(set)
    for claim in claims:
        category_surfaces[claim.claim_category].add(_surface_from_claim(claim))

    for category, surfaces in category_surfaces.items():
        if len(surfaces) >= 2:
            signals.append(
                f"{category.replace('_', ' ').title()} signals appear across {', '.join(sorted(surfaces))}."
            )

    theme_surfaces: dict[str, set[str]] = defaultdict(set)
    for claim in claims:
        for tag in claim.theme_tags:
            theme_surfaces[tag].add(_surface_from_claim(claim))

    for tag, surfaces in sorted(theme_surfaces.items()):
        if len(surfaces) >= 2 and tag not in {"owned-social", "public-reaction", "google", "meta"}:
            signals.append(
                f"The theme '{tag}' is reinforced across {', '.join(sorted(surfaces))}."
            )

    return _dedupe(signals)


def _contradictory_signals(claims: list[Claim]) -> list[str]:
    theme_counts = Counter(tag for claim in claims for tag in claim.theme_tags)
    lowered_claims = [claim.claim_text.lower() for claim in claims]
    contradictions: list[str] = []

    if (
        any(tag in theme_counts for tag in ("pricing", "transparency", "value"))
        and any(tag in theme_counts for tag in ("pricing-pushback", "confusion", "negative-reaction"))
    ):
        contradictions.append(
            "Pricing/value messaging is present, but public reaction includes pricing pushback or confusion."
        )

    if (
        any(tag in theme_counts for tag in ("simplicity", "automation"))
        and any(tag in theme_counts for tag in ("confusion", "negative-reaction"))
    ):
        contradictions.append(
            "Ease or automation messaging is present, but some public reaction suggests confusion or friction."
        )

    if (
        any(tag in theme_counts for tag in ("smb", "startups", "solopreneurs"))
        and "enterprise" in theme_counts
    ):
        contradictions.append(
            "Audience signals are split between SMB/startup positioning and enterprise positioning."
        )

    if any("transparent pricing" in text or "no hidden fees" in text for text in lowered_claims) and any(
        tag in theme_counts for tag in ("pricing-pushback", "expensive")
    ):
        contradictions.append(
            "Transparent-pricing language appears in owned messaging, but public reaction still raises pricing objections."
        )

    return _dedupe(contradictions)


def _missing_signals(state: CompetitorBriefState, coverage: dict[str, str]) -> list[str]:
    missing: list[str] = []
    for source_name in CORE_SOURCE_NAMES:
        if coverage.get(source_name) != "success":
            missing.append(f"{source_name.title()} coverage is missing or incomplete.")

    categories = {claim.claim_category for claim in state.claims}
    if "positioning" not in categories and "audience" not in categories:
        missing.append("Clear positioning or audience evidence is still missing.")
    if "pricing" not in categories:
        missing.append("Public pricing framing is still missing.")
    if not categories.intersection(RECENT_CHANGE_CATEGORIES):
        missing.append("Recent-change evidence is still missing.")
    if "messaging" not in categories and "differentiation" not in categories:
        missing.append("Cross-channel messaging or differentiation evidence is still missing.")

    return _dedupe(missing)


def _next_questions(
    coverage: dict[str, str],
    contradictory: list[str],
    missing: list[str],
) -> list[str]:
    questions: list[str] = []
    if contradictory:
        questions.append("Should I dig deeper into the contradictory signals to determine which channel is driving the mismatch?")
    if coverage.get("ads") != "success":
        questions.append("Should I check public paid-ad messaging next to compare campaign language against the website?")
    if coverage.get("press") != "success":
        questions.append("Should I look for recent launches or announcements to see whether the messaging changed recently?")
    if coverage.get("social") != "success":
        questions.append("Should I check public social themes and reaction to see how the market is responding?")
    if any("pricing" in item.lower() for item in missing):
        questions.append("Should I dig deeper into pricing framing and offers on the website?")
    return _dedupe(questions)


def _surface_from_claim(claim: Claim) -> str:
    page_type = claim.page_type.lower()
    if page_type.startswith("social-"):
        return "social"
    if page_type.startswith("ad-"):
        return "ads"
    if page_type in {"press-index", "news-article", "press-release", "blog-post", "product-update"}:
        return "press"
    return "website"


def _dedupe(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped

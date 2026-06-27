from __future__ import annotations

from igma_agent.research import ResearchCoordinator, ResearchTarget


def collect_research(
    competitor_or_domain: str,
    sources: list[str] | None = None,
) -> dict[str, object]:
    """Convenience entrypoint for the first public-source research layer."""

    target = ResearchTarget.from_competitor(competitor_or_domain)
    coordinator = ResearchCoordinator()
    report = coordinator.collect(target=target, sources=sources)
    return report.to_dict()

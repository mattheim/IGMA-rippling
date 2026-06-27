"""Research-layer primitives for public-source competitor collection."""

from igma_agent.research.coordinator import ResearchCoordinator
from igma_agent.research.models import (
    CollectedDocument,
    ResearchReport,
    ResearchTarget,
    SourceResult,
)

__all__ = [
    "CollectedDocument",
    "ResearchCoordinator",
    "ResearchReport",
    "ResearchTarget",
    "SourceResult",
]

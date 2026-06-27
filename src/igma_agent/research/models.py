from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse


SourceStatus = Literal["success", "empty", "blocked", "unavailable", "error"]


def _normalize_domain(value: str) -> str:
    candidate = value.strip().lower()
    if "://" in candidate:
        parsed = urlparse(candidate)
        return parsed.netloc or parsed.path
    return candidate.split("/")[0]


@dataclass(frozen=True)
class ResearchTarget:
    competitor: str
    domain: str
    homepage_url: str

    @classmethod
    def from_competitor(cls, competitor_or_domain: str) -> "ResearchTarget":
        raw_value = competitor_or_domain.strip()
        normalized = _normalize_domain(raw_value)
        is_domain_like = "." in normalized
        domain = normalized if is_domain_like else ""
        homepage_url = f"https://{domain}" if domain else ""
        return cls(
            competitor=raw_value,
            domain=domain,
            homepage_url=homepage_url,
        )


@dataclass
class CollectedDocument:
    url: str
    final_url: str
    title: str
    fetched_at: str
    page_type: str
    content_text: str
    discovered_urls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SourceResult:
    source_name: str
    status: SourceStatus
    collected_at: str
    documents: list[CollectedDocument] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(
        cls,
        source_name: str,
        note: str,
        collected_at: str | None = None,
    ) -> "SourceResult":
        from igma_agent.models import utc_now

        return cls(
            source_name=source_name,
            status="unavailable",
            collected_at=collected_at or utc_now(),
            notes=[note],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "status": self.status,
            "collected_at": self.collected_at,
            "documents": [document.to_dict() for document in self.documents],
            "notes": self.notes,
            "metadata": self.metadata,
        }


@dataclass
class ResearchReport:
    target: ResearchTarget
    created_at: str
    results: list[SourceResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": asdict(self.target),
            "created_at": self.created_at,
            "results": [result.to_dict() for result in self.results],
        }

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class TurnRecord:
    user_message: str
    assistant_message: str
    response_id: str | None
    created_at: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TurnRecord":
        return cls(
            user_message=payload["user_message"],
            assistant_message=payload["assistant_message"],
            response_id=payload.get("response_id"),
            created_at=payload["created_at"],
        )


@dataclass
class SessionState:
    session_id: str
    competitor: str | None
    domain: str | None
    model: str
    created_at: str
    updated_at: str
    assistant_opening: str | None = None
    latest_response_id: str | None = None
    turns: list[TurnRecord] = field(default_factory=list)

    def add_opening(self, assistant_message: str, response_id: str | None) -> None:
        self.assistant_opening = assistant_message
        self.latest_response_id = response_id
        self.updated_at = utc_now()

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
        response_id: str | None,
    ) -> None:
        self.turns.append(
            TurnRecord(
                user_message=user_message,
                assistant_message=assistant_message,
                response_id=response_id,
                created_at=utc_now(),
            )
        )
        self.latest_response_id = response_id
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SessionState":
        return cls(
            session_id=payload["session_id"],
            competitor=payload.get("competitor"),
            domain=payload.get("domain"),
            model=payload["model"],
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
            assistant_opening=payload.get("assistant_opening"),
            latest_response_id=payload.get("latest_response_id"),
            turns=[TurnRecord.from_dict(item) for item in payload.get("turns", [])],
        )

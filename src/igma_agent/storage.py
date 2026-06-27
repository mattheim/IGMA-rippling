from __future__ import annotations

import json
import re
from pathlib import Path

from igma_agent.models import SessionState, utc_now


class SessionStore:
    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def create_session(self, competitor: str, model: str) -> SessionState:
        session_id = self._build_session_id(competitor)
        session = SessionState(
            session_id=session_id,
            competitor=competitor,
            model=model,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        self.save_session(session)
        return session

    def load_session(self, session_id: str) -> SessionState:
        path = self.session_dir(session_id) / "session.json"
        if not path.exists():
            raise FileNotFoundError(f"Session '{session_id}' was not found in {self._base_dir}.")

        payload = json.loads(path.read_text(encoding="utf-8"))
        return SessionState.from_dict(payload)

    def save_session(self, session: SessionState) -> None:
        session_dir = self.session_dir(session.session_id)
        session_dir.mkdir(parents=True, exist_ok=True)

        session_path = session_dir / "session.json"
        transcript_path = session_dir / "transcript.md"

        session_path.write_text(
            json.dumps(session.to_dict(), indent=2),
            encoding="utf-8",
        )
        transcript_path.write_text(self._render_transcript(session), encoding="utf-8")

    def session_dir(self, session_id: str) -> Path:
        return self._base_dir / session_id

    def _build_session_id(self, competitor: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", competitor.lower()).strip("-")
        timestamp = utc_now().replace(":", "-")
        return f"{slug}-{timestamp}"

    def _render_transcript(self, session: SessionState) -> str:
        lines = [
            f"# Session {session.session_id}",
            "",
            f"- Competitor: {session.competitor}",
            f"- Model: {session.model}",
            f"- Created: {session.created_at}",
            f"- Updated: {session.updated_at}",
            "",
        ]

        if session.assistant_opening:
            lines.extend(
                [
                    "## Assistant Opening",
                    "",
                    session.assistant_opening,
                    "",
                ]
            )

        if session.turns:
            lines.append("## Conversation")
            lines.append("")

        for turn in session.turns:
            lines.extend(
                [
                    "### User",
                    "",
                    turn.user_message,
                    "",
                    "### Assistant",
                    "",
                    turn.assistant_message,
                    "",
                ]
            )

        return "\n".join(lines).strip() + "\n"

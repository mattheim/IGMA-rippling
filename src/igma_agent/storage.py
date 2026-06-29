from __future__ import annotations

import json
import re
from pathlib import Path

from igma_agent.models import SessionState, utc_now
from igma_agent.research.briefing import build_export_payload, render_markdown_brief
from igma_agent.research.models import CompetitorBriefState, ResearchToolResult
from igma_agent.research.synthesis import synthesize_brief_state


class SessionStore:
    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def create_session(self, competitor: str | None, model: str) -> SessionState:
        session_id = self._build_session_id(competitor)
        session = SessionState(
            session_id=session_id,
            competitor=competitor,
            domain=None,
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

    def save_research_result(self, session_id: str, result: ResearchToolResult) -> tuple[Path, Path]:
        session_dir = self.session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)

        timestamp = utc_now().replace(":", "-")
        json_path = session_dir / f"research-{timestamp}.json"
        markdown_path = session_dir / f"research-{timestamp}.md"

        json_path.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )
        markdown_path.write_text(self._render_research_summary(result), encoding="utf-8")
        self.update_brief_state(session_id, result)
        return json_path, markdown_path

    def load_brief_state(self, session_id: str) -> CompetitorBriefState | None:
        path = self.session_dir(session_id) / "brief_state.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CompetitorBriefState.from_dict(payload)

    def update_brief_state(self, session_id: str, result: ResearchToolResult) -> CompetitorBriefState:
        session_dir = self.session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        state = self.load_brief_state(session_id)
        if state is None:
            state = CompetitorBriefState(
                competitor=result.request.competitor,
                domain=result.request.domain,
                created_at=result.completed_at,
                updated_at=result.completed_at,
            )
        state.merge_research_result(result)
        state.synthesis = synthesize_brief_state(state)
        self.save_brief_state(session_id, state)
        return state

    def save_brief_state(self, session_id: str, state: CompetitorBriefState) -> Path:
        path = self.session_dir(session_id) / "brief_state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
        return path

    def export_brief(self, session_id: str) -> tuple[Path, Path]:
        state = self.load_brief_state(session_id)
        if state is None:
            raise FileNotFoundError("No brief state exists yet. Run at least one research step first.")
        if state.synthesis is None:
            state.synthesis = synthesize_brief_state(state)
            self.save_brief_state(session_id, state)

        session_dir = self.session_dir(session_id)
        json_path = session_dir / "brief.json"
        markdown_path = session_dir / "brief.md"
        json_path.write_text(json.dumps(build_export_payload(state), indent=2), encoding="utf-8")
        markdown_path.write_text(render_markdown_brief(state), encoding="utf-8")
        return json_path, markdown_path

    def session_dir(self, session_id: str) -> Path:
        return self._base_dir / session_id

    def _build_session_id(self, competitor: str | None) -> str:
        base_value = competitor or "session"
        slug = re.sub(r"[^a-z0-9]+", "-", base_value.lower()).strip("-")
        timestamp = utc_now().replace(":", "-")
        return f"{slug}-{timestamp}"

    def _render_transcript(self, session: SessionState) -> str:
        lines = [
            f"# Session {session.session_id}",
            "",
            f"- Competitor: {session.competitor or 'not set yet'}",
            f"- Domain: {session.domain or 'not set yet'}",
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

    def _render_research_summary(self, result: ResearchToolResult) -> str:
        lines = [
            f"# Research Run for {result.request.competitor}",
            "",
            f"- Goal: {result.request.research_goal}",
            f"- Sources: {', '.join(result.request.preferred_sources) if result.request.preferred_sources else 'auto'}",
            f"- Depth: {result.request.depth}",
            f"- Completed: {result.completed_at}",
            "",
        ]

        for analysis in result.analyses:
            lines.extend(
                [
                    f"## {analysis.source_name.title()}",
                    "",
                    f"- Collection status: {analysis.collection_status}",
                    f"- Coverage level: {analysis.metadata.get('coverage_level', 'unknown')}",
                    f"- Confidence: {analysis.confidence}",
                    f"- Summary: {analysis.summary}",
                ]
            )
            if analysis.key_findings:
                lines.append(f"- Key findings: {' | '.join(analysis.key_findings)}")
            if analysis.notable_gaps:
                lines.append(f"- Notable gaps: {' | '.join(analysis.notable_gaps)}")
            if analysis.documents_used:
                lines.append(f"- Documents used: {' | '.join(analysis.documents_used)}")
            if analysis.notes:
                lines.append(f"- Notes: {' | '.join(analysis.notes)}")
            lines.append("")

            for claim in analysis.claims[:10]:
                lines.extend(
                    [
                        f"### {claim.claim_category.title()}",
                        "",
                        claim.claim_text,
                        "",
                        f"- Confidence: {claim.confidence}",
                        f"- Source: {claim.source_url}",
                        f"- Tags: {', '.join(claim.theme_tags) if claim.theme_tags else 'none'}",
                        "",
                    ]
                )

        return "\n".join(lines).strip() + "\n"

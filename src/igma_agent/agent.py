from __future__ import annotations

import re

from igma_agent.models import SessionState
from igma_agent.research.models import ResearchRequest, ResearchTarget, ResearchToolResult
from igma_agent.research.tool import ResearchTool
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.prompts import build_bootstrap_message
from igma_agent.storage import SessionStore


class ConversationalAgent:
    def __init__(
        self,
        client: OpenAIModelClient,
        store: SessionStore,
        research_tool: ResearchTool | None = None,
    ) -> None:
        self._client = client
        self._store = store
        self._research_tool = research_tool

    def ensure_opening(self, session: SessionState) -> str:
        if session.assistant_opening:
            return session.assistant_opening

        reply = self._client.respond(build_bootstrap_message(session.competitor))
        session.add_opening(reply.text, reply.response_id)
        self._store.save_session(session)
        return reply.text

    def reply(self, session: SessionState, user_message: str) -> str:
        inferred_competitor = self._infer_competitor(session, user_message)
        reply = self._client.respond(
            user_message=user_message,
            previous_response_id=session.latest_response_id,
        )
        if inferred_competitor and session.competitor != inferred_competitor:
            session.competitor = inferred_competitor
        session.add_turn(user_message, reply.text, reply.response_id)
        self._store.save_session(session)
        return reply.text

    def run_research(self, session: SessionState, goal: str = "") -> tuple[str, ResearchToolResult]:
        if self._research_tool is None:
            raise RuntimeError("Research tool is not configured for this agent.")
        if not session.competitor:
            inferred_competitor = self._infer_competitor(session, goal)
            if inferred_competitor:
                session.competitor = inferred_competitor
        if not session.competitor:
            raise RuntimeError(
                "No competitor is set yet. Tell the assistant which competitor or domain to analyze first."
            )

        request = self._build_research_request(session, goal)
        result = self._research_tool.run(request)
        json_path, markdown_path = self._store.save_research_result(session.session_id, result)
        reply = self._format_research_reply(result, json_path=str(json_path), markdown_path=str(markdown_path))
        session.add_turn(f"/research {goal}".strip(), reply, None)
        self._store.save_session(session)
        return reply, result

    def _build_research_request(self, session: SessionState, goal: str) -> ResearchRequest:
        if not session.competitor:
            raise RuntimeError("No competitor is set for this session.")
        target = ResearchTarget.from_competitor(session.competitor)
        if not target.domain:
            raise RuntimeError(
                f"Research currently needs a domain for website collection. I captured '{session.competitor}', "
                "but not a domain yet. Please provide something like `gusto.com`."
            )
        normalized_goal = goal.strip() or "Understand the competitor's website positioning, pricing, and messaging."
        focus_areas = self._extract_focus_areas(normalized_goal)

        return ResearchRequest(
            competitor=session.competitor,
            domain=target.domain or None,
            research_goal=normalized_goal,
            focus_areas=focus_areas,
            preferred_sources=["website"],
            questions_to_answer=self._build_questions(focus_areas),
            depth="quick",
        )

    def _extract_focus_areas(self, goal: str) -> list[str]:
        focus_map = {
            "pricing": "pricing",
            "positioning": "positioning",
            "message": "messaging",
            "messaging": "messaging",
            "smb": "SMB positioning",
            "small business": "SMB positioning",
            "startup": "startup messaging",
            "audience": "target audience",
            "compare": "competitive differentiation",
        }
        lowered = goal.lower()
        focus_areas: list[str] = []

        for token, label in focus_map.items():
            if token in lowered and label not in focus_areas:
                focus_areas.append(label)

        return focus_areas or ["positioning", "pricing", "messaging"]

    def _build_questions(self, focus_areas: list[str]) -> list[str]:
        questions = []
        if "pricing" in focus_areas:
            questions.append("What pricing language and offers are emphasized?")
        if "positioning" in focus_areas or "SMB positioning" in focus_areas:
            questions.append("Who is the core audience and how is the product positioned?")
        if "messaging" in focus_areas or "startup messaging" in focus_areas:
            questions.append("What messaging themes are repeated across the website?")
        return questions

    def _format_research_reply(
        self,
        result: ResearchToolResult,
        *,
        json_path: str,
        markdown_path: str,
    ) -> str:
        lines = [
            f"Research completed for {result.request.competitor}.",
            f"Goal: {result.request.research_goal}",
            f"Artifacts: {markdown_path} and {json_path}",
            "",
        ]

        for analysis in result.analyses:
            lines.append(f"{analysis.source_name.title()}: {analysis.summary}")
            if analysis.notes:
                lines.append(f"Notes: {' | '.join(analysis.notes)}")
            for claim in analysis.claims[:5]:
                lines.append(
                    f"- [{claim.claim_category} | {claim.confidence}] {claim.claim_text} ({claim.source_url})"
                )
            lines.append("")

        return "\n".join(lines).strip()

    def _infer_competitor(self, session: SessionState, user_message: str) -> str | None:
        if session.competitor:
            return None

        message = user_message.strip()
        if not message:
            return None

        domain_match = re.search(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", message.lower())
        if domain_match:
            return domain_match.group(0)

        phrase_patterns = [
            r"(?:analyze|research|review|check|investigate|compare|look at)\s+"
            r"([A-Za-z0-9][A-Za-z0-9&.\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&.\-]*){0,2})"
            r"(?:'s|\s+(?:pricing|positioning|messaging|marketing|ads|ad|social|press|website|product|features|plans|strategy)|$)",
            r"(?:about|for)\s+"
            r"([A-Za-z0-9][A-Za-z0-9&.\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&.\-]*){0,2})"
            r"(?:'s|\s+(?:pricing|positioning|messaging|marketing|ads|ad|social|press|website|product|features|plans|strategy)|$)",
        ]
        for pattern in phrase_patterns:
            match = re.search(pattern, message, flags=re.IGNORECASE)
            if match:
                candidate = self._clean_competitor_candidate(match.group(1))
                if candidate:
                    return candidate

        cleaned = re.sub(
            r"^(analyze|research|look at|review|check|investigate)\s+",
            "",
            message,
            flags=re.IGNORECASE,
        ).strip(" .")
        candidate = self._clean_competitor_candidate(cleaned)
        if candidate and 0 < len(candidate.split()) <= 4:
            return candidate

        return None

    def _clean_competitor_candidate(self, candidate: str) -> str:
        cleaned = re.sub(
            r"\b(customer|customers|brand|pricing|positioning|messaging|marketing|ads|ad|social|press|website|product|features|plans|strategy)\b.*$",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip(" .,:;!?")
        return cleaned

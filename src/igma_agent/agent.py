from __future__ import annotations

import re
from typing import Callable, Literal

from pydantic import BaseModel, Field

from igma_agent.models import SessionState
from igma_agent.prompts import (
    AGENT_LOOP_SYSTEM_PROMPT,
    build_agent_loop_input,
    build_bootstrap_message,
)
from igma_agent.research.models import ResearchDepth, ResearchRequest, ResearchTarget, ResearchToolResult
from igma_agent.research.tool import ResearchTool
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.services import LLMService
from igma_agent.storage import SessionStore

MAX_AGENT_STEPS = 3
ToolSourceName = Literal["website", "press", "social", "ads"]
StatusCallback = Callable[[str], None]


class AgentDecision(BaseModel):
    action: Literal["ask_user", "run_research", "respond"]
    assistant_message: str = ""
    competitor: str | None = None
    domain: str | None = None
    research_goal: str | None = None
    focus_areas: list[str] = Field(default_factory=list)
    preferred_sources: list[ToolSourceName] = Field(default_factory=list)
    depth: ResearchDepth = "quick"


class ConversationalAgent:
    def __init__(
        self,
        client: OpenAIModelClient,
        store: SessionStore,
        llm_service: LLMService,
        research_tool: ResearchTool | None = None,
    ) -> None:
        self._client = client
        self._store = store
        self._llm_service = llm_service
        self._research_tool = research_tool

    def ensure_opening(self, session: SessionState, status_callback: StatusCallback | None = None) -> str:
        if session.assistant_opening:
            return session.assistant_opening

        self._emit_status(status_callback, "Preparing the conversation...")
        opening_target = session.competitor or session.domain
        reply = self._client.respond(build_bootstrap_message(opening_target))
        session.add_opening(reply.text, reply.response_id)
        self._store.save_session(session)
        return reply.text

    def reply(
        self,
        session: SessionState,
        user_message: str,
        status_callback: StatusCallback | None = None,
    ) -> str:
        self._update_session_target(session, user_message)
        if self._looks_like_export_request(user_message):
            try:
                return self.export_brief(session, status_callback=status_callback)
            except FileNotFoundError:
                assistant_reply = "I do not have any accumulated research to export yet. Ask me to analyze a competitor first."
                session.add_turn(user_message, assistant_reply, None)
                self._store.save_session(session)
                return assistant_reply
        tool_observations: list[str] = []
        self._emit_status(status_callback, "Thinking through your request...")

        for _ in range(MAX_AGENT_STEPS):
            self._emit_status(status_callback, "Considering our options...")
            decision = self._plan_next_action(session, user_message, tool_observations)
            self._apply_decision_target(session, decision)

            if decision.action == "run_research":
                try:
                    observation = self._execute_research_step(
                        session,
                        decision,
                        fallback_goal=user_message,
                        status_callback=status_callback,
                    )
                except RuntimeError as exc:
                    assistant_reply = str(exc)
                    session.add_turn(user_message, assistant_reply, None)
                    self._store.save_session(session)
                    return assistant_reply
                tool_observations.append(observation)
                continue

            self._emit_status(status_callback, "Composing the best response...")
            assistant_reply = decision.assistant_message.strip() or self._fallback_reply(session)
            session.add_turn(user_message, assistant_reply, None)
            self._store.save_session(session)
            return assistant_reply

        assistant_reply = (
            tool_observations[-1]
            if tool_observations
            else "I’m not confident enough to proceed. Please give me the competitor domain and the specific focus area you want analyzed."
        )
        session.add_turn(user_message, assistant_reply, None)
        self._store.save_session(session)
        return assistant_reply

    def run_research(
        self,
        session: SessionState,
        goal: str = "",
        status_callback: StatusCallback | None = None,
    ) -> tuple[str, ResearchToolResult]:
        if self._research_tool is None:
            raise RuntimeError("Research tool is not configured for this agent.")
        self._update_session_target(session, goal)
        request = self._build_research_request(
            session,
            goal or "Understand the competitor's website positioning, pricing, and messaging.",
        )
        self._emit_status(status_callback, self._research_status_message(request.preferred_sources))
        result = self._research_tool.run(request)
        self._emit_status(status_callback, "Reviewing the collected evidence...")
        json_path, markdown_path = self._store.save_research_result(session.session_id, result)
        reply = self._format_research_reply(result, json_path=str(json_path), markdown_path=str(markdown_path))
        session.add_turn(f"/research {goal}".strip(), reply, None)
        self._store.save_session(session)
        return reply, result

    def export_brief(self, session: SessionState, status_callback: StatusCallback | None = None) -> str:
        self._emit_status(status_callback, "Preparing the brief export...")
        json_path, markdown_path = self._store.export_brief(session.session_id)
        reply = (
            "Brief exported.\n"
            f"Markdown: {markdown_path}\n"
            f"JSON: {json_path}"
        )
        session.add_turn("/export", reply, None)
        self._store.save_session(session)
        return reply

    def _plan_next_action(
        self,
        session: SessionState,
        user_message: str,
        tool_observations: list[str],
    ) -> AgentDecision:
        recent_conversation = self._render_recent_conversation(session)
        tool_observations_text = "\n\n".join(tool_observations)
        planner_input = build_agent_loop_input(
            competitor=session.competitor,
            domain=session.domain,
            latest_user_message=user_message,
            recent_conversation=recent_conversation,
            tool_observations=tool_observations_text,
        )
        try:
            return self._llm_service.generate_structured(
                instructions=AGENT_LOOP_SYSTEM_PROMPT,
                user_input=planner_input,
                response_model=AgentDecision,
            )
        except Exception:
            return self._fallback_decision(session, user_message, tool_observations)

    def _build_research_request(
        self,
        session: SessionState,
        goal: str,
        *,
        focus_areas: list[str] | None = None,
        preferred_sources: list[ToolSourceName] | None = None,
        depth: ResearchDepth = "quick",
        domain_override: str | None = None,
        competitor_override: str | None = None,
    ) -> ResearchRequest:
        competitor_value = competitor_override or session.competitor or session.domain
        if not competitor_value:
            raise RuntimeError("No competitor is set for this session.")

        domain_value = domain_override or session.domain
        if not domain_value:
            target = ResearchTarget.from_competitor(competitor_value)
            domain_value = target.domain or None

        if not domain_value:
            raise RuntimeError(
                f"Research currently needs a domain for live collection. I captured '{competitor_value}', "
                "but not a domain yet. Please provide something like `gusto.com`."
            )
        normalized_goal = goal.strip() or "Understand the competitor's website positioning, pricing, and messaging."
        normalized_focus_areas = focus_areas or self._extract_focus_areas(normalized_goal)
        session.domain = domain_value

        return ResearchRequest(
            competitor=competitor_value,
            domain=domain_value,
            research_goal=normalized_goal,
            focus_areas=normalized_focus_areas,
            preferred_sources=list(preferred_sources or self._default_sources_for_focus_areas(normalized_focus_areas)),
            questions_to_answer=self._build_questions(normalized_focus_areas),
            depth=depth,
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
            "recent": "recent changes",
            "announcement": "recent changes",
            "announce": "recent changes",
            "launch": "recent changes",
            "news": "recent changes",
            "product update": "recent changes",
            "release": "recent changes",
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
        if "recent changes" in focus_areas:
            questions.append("What launches, announcements, or product updates appear recently?")
        return questions

    def _default_sources_for_focus_areas(self, focus_areas: list[str]) -> list[ToolSourceName]:
        if "recent changes" in focus_areas:
            return ["press"]
        return ["website"]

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
                claim_prefix = f"{claim.source_date} - " if claim.source_date else ""
                lines.append(
                    f"- [{claim.claim_category} | {claim.confidence}] {claim_prefix}{claim.claim_text} ({claim.source_url})"
                )
            lines.append("")

        return "\n".join(lines).strip()

    def _update_session_target(self, session: SessionState, user_message: str) -> None:
        inferred_domain = self._infer_domain(user_message)
        if inferred_domain:
            session.domain = inferred_domain
            if session.competitor is None:
                session.competitor = inferred_domain

        inferred_competitor = self._infer_competitor(user_message)
        if inferred_competitor and session.competitor != inferred_competitor:
            session.competitor = inferred_competitor

    def _apply_decision_target(self, session: SessionState, decision: AgentDecision) -> None:
        if decision.domain:
            session.domain = decision.domain
            if not session.competitor:
                session.competitor = decision.domain
        if decision.competitor:
            session.competitor = decision.competitor

    def _infer_domain(self, user_message: str) -> str | None:
        message = user_message.strip()
        if not message:
            return None
        domain_match = re.search(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", message.lower())
        if domain_match:
            return domain_match.group(0)
        return None

    def _infer_competitor(self, user_message: str) -> str | None:
        message = user_message.strip()
        if not message:
            return None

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

    def _render_recent_conversation(self, session: SessionState, max_turns: int = 6) -> str:
        lines: list[str] = []
        for turn in session.turns[-max_turns:]:
            lines.append(f"User: {turn.user_message}")
            lines.append(f"Assistant: {turn.assistant_message}")
        return "\n".join(lines)

    def _execute_research_step(
        self,
        session: SessionState,
        decision: AgentDecision,
        *,
        fallback_goal: str,
        status_callback: StatusCallback | None = None,
    ) -> str:
        if self._research_tool is None:
            return "Research tool is not configured, so I cannot run live research."

        request = self._build_research_request(
            session,
            decision.research_goal or fallback_goal,
            focus_areas=decision.focus_areas or None,
            preferred_sources=decision.preferred_sources or None,
            depth=decision.depth,
            domain_override=decision.domain,
            competitor_override=decision.competitor,
        )
        self._emit_status(status_callback, self._research_status_message(request.preferred_sources))
        result = self._research_tool.run(request)
        self._emit_status(status_callback, "Reviewing the collected evidence...")
        json_path, markdown_path = self._store.save_research_result(session.session_id, result)
        return self._format_research_reply(
            result,
            json_path=str(json_path),
            markdown_path=str(markdown_path),
        )

    def _fallback_decision(
        self,
        session: SessionState,
        user_message: str,
        tool_observations: list[str],
    ) -> AgentDecision:
        lowered = user_message.lower()
        if tool_observations:
            return AgentDecision(action="respond", assistant_message=tool_observations[-1])
        if any(
            token in lowered
            for token in (
                "research",
                "analyze",
                "pricing",
                "positioning",
                "messaging",
                "recent",
                "announcement",
                "launch",
                "news",
                "product update",
            )
        ):
            if not session.domain and not self._infer_domain(user_message):
                return AgentDecision(
                    action="ask_user",
                    assistant_message="I can run live website and press research, but I need the company domain first. Please provide something like `gusto.com`.",
                )
            preferred_sources: list[ToolSourceName] = ["website"]
            if any(
                token in lowered
                for token in ("recent", "announcement", "launch", "news", "product update", "release")
            ):
                preferred_sources = ["press"]
            return AgentDecision(
                action="run_research",
                assistant_message="",
                research_goal=user_message,
                focus_areas=self._extract_focus_areas(user_message),
                preferred_sources=preferred_sources,
                depth="quick",
            )
        return AgentDecision(
            action="ask_user",
            assistant_message="Which competitor or domain do you want analyzed, and what should I focus on?",
        )

    def _fallback_reply(self, session: SessionState) -> str:
        if session.domain or session.competitor:
            return "Tell me what you want to learn about this competitor, and I’ll decide whether to ask a clarifying question or run research."
        return "Which competitor or domain do you want analyzed?"

    def _looks_like_export_request(self, user_message: str) -> bool:
        lowered = user_message.lower()
        return (
            "brief" in lowered
            and any(token in lowered for token in ("generate", "export", "create", "final", "markdown", "json"))
        )

    def _research_status_message(self, sources: list[str]) -> str:
        source_labels = ", ".join(sources) if sources else "available"
        return f"Running live {source_labels} research..."

    def _emit_status(self, status_callback: StatusCallback | None, message: str) -> None:
        if status_callback is not None:
            status_callback(message)

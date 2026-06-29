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
from igma_agent.research.models import (
    CompetitorBriefState,
    ResearchDepth,
    ResearchRequest,
    ResearchTarget,
    ResearchToolResult,
)
from igma_agent.research.tool import ResearchTool
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.services import LLMService
from igma_agent.storage import SessionStore

MAX_AGENT_STEPS = 3
ToolSourceName = Literal["website", "press", "social", "ads"]
StatusCallback = Callable[[str], None]
BROAD_FOCUS_TERMS = {"positioning", "messaging", "strategy", "audience", "brand"}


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
        self._restore_session_target_from_brief_state(session)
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
        self._restore_session_target_from_brief_state(session)
        self._update_session_target(session, goal)
        request = self._build_research_request(
            session,
            goal or "Understand the competitor's website positioning, pricing, and messaging.",
        )
        self._emit_status(status_callback, self._research_status_message(request.preferred_sources))
        result = self._research_tool.run(request)
        self._emit_status(status_callback, "Reviewing the collected evidence...")
        json_path, markdown_path = self._store.save_research_result(session.session_id, result)
        brief_state = self._store.load_brief_state(session.session_id)
        reply = self._format_research_reply(
            result,
            json_path=str(json_path),
            markdown_path=str(markdown_path),
            brief_state=brief_state,
        )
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
        brief_state = self._store.load_brief_state(session.session_id)
        self._apply_brief_state_to_session(session, brief_state)
        recent_conversation = self._render_recent_conversation(session)
        tool_observations_text = "\n\n".join(tool_observations)
        planner_input = build_agent_loop_input(
            competitor=session.competitor,
            domain=session.domain,
            latest_user_message=user_message,
            recent_conversation=recent_conversation,
            tool_observations=tool_observations_text,
            brief_state_summary=self._render_brief_state_summary(brief_state),
            research_gaps=self._render_research_gaps(session, brief_state),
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
            "ads": "paid ads",
            "paid": "paid ads",
            "campaign": "paid ads",
            "creative": "paid ads",
            "cta": "paid ads",
            "ad library": "paid ads",
            "transparency": "paid ads",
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
            "social": "social themes",
            "youtube": "social themes",
            "reddit": "public reaction",
            "engagement": "public reaction",
            "sentiment": "public reaction",
            "reaction": "public reaction",
            "community": "public reaction",
            "webinar": "social themes",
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
            questions.append("How is pricing framed in the competitor's public marketing, and what offers or packages are emphasized?")
        if "positioning" in focus_areas or "SMB positioning" in focus_areas:
            questions.append("Who is the core audience and how is the company positioning itself across public channels?")
        if "messaging" in focus_areas or "startup messaging" in focus_areas:
            questions.append("What messaging themes are repeated across the competitor's public marketing channels?")
        if "recent changes" in focus_areas:
            questions.append("What launches, announcements, or new public emphases appear recently?")
        if "paid ads" in focus_areas:
            questions.append("What messaging angles, CTAs, and offer language appear in public paid ads?")
        if "social themes" in focus_areas:
            questions.append("What themes are amplified on public channels like YouTube or webinars?")
        if "public reaction" in focus_areas:
            questions.append("How do public discussions appear to react to this competitor's positioning?")
        return questions

    def _default_sources_for_focus_areas(self, focus_areas: list[str]) -> list[ToolSourceName]:
        source_bundles = {
            "pricing": ["website", "press"],
            "positioning": ["website", "press", "social"],
            "SMB positioning": ["website", "press", "social"],
            "messaging": ["website", "social", "press"],
            "startup messaging": ["website", "social", "press"],
            "target audience": ["website", "social", "press"],
            "competitive differentiation": ["website", "press", "social"],
            "recent changes": ["press", "website", "social"],
            "paid ads": ["ads"],
            "social themes": ["social", "website", "press"],
            "public reaction": ["social", "website", "press"],
        }
        ordered_sources: list[ToolSourceName] = []
        for focus_area in focus_areas:
            for source_name in source_bundles.get(focus_area, []):
                if source_name not in ordered_sources:
                    ordered_sources.append(source_name)
        return ordered_sources or ["website", "press"]

    def _format_research_reply(
        self,
        result: ResearchToolResult,
        *,
        json_path: str,
        markdown_path: str,
        brief_state: CompetitorBriefState | None = None,
    ) -> str:
        lines = [
            f"Research completed for {result.request.competitor}.",
            f"Goal: {result.request.research_goal}",
            "",
            "Artifacts:",
            f"- Markdown: {markdown_path}",
            f"- JSON: {json_path}",
            "",
        ]

        for analysis in result.analyses:
            coverage_level = analysis.metadata.get("coverage_level", "unknown")
            lines.append(
                f"{analysis.source_name.title()} [{analysis.collection_status}, coverage={coverage_level}, confidence={analysis.confidence}]"
            )
            lines.append(f"- Summary: {analysis.summary}")
            if analysis.key_findings:
                lines.append("- Key findings:")
                for finding in analysis.key_findings[:3]:
                    lines.append(f"  - {finding}")
            if analysis.notes:
                lines.append("- Notes:")
                for note in analysis.notes[:4]:
                    lines.append(f"  - {note}")
            for claim in analysis.claims[:5]:
                claim_prefix = f"{claim.source_date} - " if claim.source_date else ""
                lines.append(
                    f"- [{claim.claim_category} | {claim.confidence}] {claim_prefix}{claim.claim_text}"
                )
                lines.append(f"  Source: {claim.source_url}")
            lines.append("")

        if brief_state and brief_state.synthesis:
            lines.extend(
                [
                    "Cross-source synthesis:",
                    f"- {brief_state.synthesis.summary}",
                ]
            )
            for signal in brief_state.synthesis.reinforcing_signals[:2]:
                lines.append(f"- Reinforcing: {signal}")
            for signal in brief_state.synthesis.contradictory_signals[:2]:
                lines.append(f"- Contradictory: {signal}")
            for signal in brief_state.synthesis.missing_signals[:2]:
                lines.append(f"- Missing: {signal}")
            lines.append("")

        source_issues = self._summarize_source_issues(result)
        if source_issues:
            lines.append("Source limitations:")
            lines.extend(f"- {issue}" for issue in source_issues)
            lines.append("")

        next_step = self._build_post_research_follow_up(result, brief_state=brief_state)
        if next_step:
            lines.append(f"Next step: {next_step}")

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
        brief_state = self._store.load_brief_state(session.session_id)
        return self._format_research_reply(
            result,
            json_path=str(json_path),
            markdown_path=str(markdown_path),
            brief_state=brief_state,
        )

    def _fallback_decision(
        self,
        session: SessionState,
        user_message: str,
        tool_observations: list[str],
    ) -> AgentDecision:
        brief_state = self._store.load_brief_state(session.session_id)
        self._apply_brief_state_to_session(session, brief_state)
        lowered = user_message.lower()
        if tool_observations:
            return AgentDecision(action="respond", assistant_message=tool_observations[-1])
        if not (session.competitor or session.domain):
            return AgentDecision(
                action="ask_user",
                assistant_message="Which competitor or domain do you want analyzed first?",
            )
        if self._needs_clarification(user_message):
            return AgentDecision(
                action="ask_user",
                assistant_message=self._build_clarifying_question(session, user_message),
            )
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
                "ads",
                "paid",
                "campaign",
                "creative",
                "cta",
                "ad library",
                "transparency",
                "social",
                "youtube",
                "reddit",
                "engagement",
                "sentiment",
                "reaction",
                "community",
            )
        ):
            if not session.domain and not self._infer_domain(user_message):
                return AgentDecision(
                    action="ask_user",
                    assistant_message="I can run live website, press, social, and public ads research, but I need the company domain first. Please provide something like `gusto.com`.",
                )
            preferred_sources: list[ToolSourceName] = ["website"]
            if any(
                token in lowered
                for token in ("recent", "announcement", "launch", "news", "product update", "release")
            ):
                preferred_sources = ["press", "website", "social"]
            elif any(token in lowered for token in ("ads", "paid", "campaign", "creative", "cta", "ad library", "transparency")):
                preferred_sources = ["ads"]
            elif any(
                token in lowered
                for token in ("social", "youtube", "reddit", "engagement", "sentiment", "reaction", "community")
            ):
                preferred_sources = ["social"]
            else:
                preferred_sources = self._default_sources_for_focus_areas(
                    self._extract_focus_areas(user_message)
                )
            if preferred_sources == ["social"]:
                preferred_sources = ["social", "website"]
            return AgentDecision(
                action="run_research",
                assistant_message="",
                research_goal=user_message,
                focus_areas=self._extract_focus_areas(user_message),
                preferred_sources=preferred_sources,
                depth="quick",
            )
        if any(
            token in lowered
            for token in (
                "what next",
                "next step",
                "where next",
                "keep going",
                "go deeper",
                "dig deeper",
                "what else",
                "continue",
            )
        ):
            return AgentDecision(
                action="ask_user",
                assistant_message=self._build_collaborative_follow_up(
                    competitor=session.competitor,
                    domain=session.domain,
                    brief_state=brief_state,
                ),
            )
        return AgentDecision(
            action="ask_user",
            assistant_message=self._build_collaborative_follow_up(
                competitor=session.competitor,
                domain=session.domain,
                brief_state=brief_state,
            ),
        )

    def _fallback_reply(self, session: SessionState) -> str:
        if session.domain or session.competitor:
            return "Tell me what you want to learn about this competitor, and I’ll decide whether to ask a clarifying question or run research."
        return "Which competitor or domain do you want analyzed?"

    def _restore_session_target_from_brief_state(self, session: SessionState) -> None:
        self._apply_brief_state_to_session(
            session,
            self._store.load_brief_state(session.session_id),
        )

    def _needs_clarification(self, user_message: str) -> bool:
        lowered = user_message.lower()
        if not any(term in lowered for term in BROAD_FOCUS_TERMS):
            return False
        if "positioning" in lowered and not any(
            token in lowered
            for token in ("product", "brand", "smb", "small business", "enterprise", "startup", "mid-market")
        ):
            return True
        if "messaging" in lowered and not any(
            token in lowered
            for token in ("pricing", "ads", "paid", "social", "customer", "homepage", "campaign", "product", "brand")
        ):
            return True
        if "audience" in lowered and not any(
            token in lowered
            for token in ("smb", "small business", "enterprise", "startup", "hr", "finance", "it", "buyer")
        ):
            return True
        if "strategy" in lowered or ("brand" in lowered and "positioning" not in lowered):
            return True
        return False

    def _build_clarifying_question(self, session: SessionState, user_message: str) -> str:
        lowered = user_message.lower()
        target = session.competitor or session.domain or "this competitor"
        domain_prompt = ""
        if not session.domain:
            domain_prompt = " If you want live research after that, please include the company domain too."
        if "positioning" in lowered:
            return (
                f"For {target}, should I focus on stated website positioning, broader public messaging themes, or signs of a recent positioning shift?"
                f"{domain_prompt}"
            )
        if "messaging" in lowered:
            return (
                f"For {target}, do you want website messaging, broader public channel messaging, or how the messaging may be shifting recently?"
                f"{domain_prompt}"
            )
        if "audience" in lowered:
            return (
                f"For {target}, which audience should I focus on: SMB, enterprise, startups, or a specific buyer like HR or finance?"
                f"{domain_prompt}"
            )
        return f"What specific angle should I focus on for {target}?{domain_prompt}"

    def _apply_brief_state_to_session(
        self,
        session: SessionState,
        brief_state: CompetitorBriefState | None,
    ) -> None:
        if brief_state is None:
            return
        if not session.competitor and brief_state.competitor:
            session.competitor = brief_state.competitor
        if not session.domain and brief_state.domain:
            session.domain = brief_state.domain

    def _render_brief_state_summary(self, brief_state: CompetitorBriefState | None) -> str:
        if brief_state is None:
            return "No persisted brief state yet."

        coverage = self._latest_source_statuses(brief_state)
        claims_preview = []
        for claim in brief_state.claims[:5]:
            claim_prefix = f"{claim.claim_category}: "
            if claim.source_date:
                claim_prefix = f"{claim.claim_category} ({claim.source_date}): "
            claims_preview.append(f"- {claim_prefix}{claim.claim_text}")

        coverage_text = ", ".join(
            f"{source}={status}" for source, status in coverage.items()
        ) or "none"

        lines = [
            f"Competitor: {brief_state.competitor or 'unknown'}",
            f"Domain: {brief_state.domain or 'unknown'}",
            f"Goals explored: {', '.join(brief_state.research_goals) if brief_state.research_goals else 'none yet'}",
            f"Focus areas covered: {', '.join(brief_state.focus_areas) if brief_state.focus_areas else 'none yet'}",
            f"Source coverage: {coverage_text}",
            f"Claim count: {len(brief_state.claims)}",
            f"Latest completed at: {brief_state.latest_completed_at or 'unknown'}",
        ]
        if brief_state.notes:
            lines.append(f"Known notes: {' | '.join(brief_state.notes[:3])}")
        if brief_state.synthesis:
            lines.append(f"Cross-source synthesis: {brief_state.synthesis.summary}")
            if brief_state.synthesis.reinforcing_signals:
                lines.append(
                    f"Reinforcing signals: {' | '.join(brief_state.synthesis.reinforcing_signals[:2])}"
                )
            if brief_state.synthesis.contradictory_signals:
                lines.append(
                    f"Contradictory signals: {' | '.join(brief_state.synthesis.contradictory_signals[:2])}"
                )
            if brief_state.synthesis.missing_signals:
                lines.append(
                    f"Missing signals: {' | '.join(brief_state.synthesis.missing_signals[:2])}"
                )
        source_findings = self._render_source_findings(brief_state)
        if source_findings:
            lines.append("Latest source-level findings:")
            lines.extend(source_findings)
        if claims_preview:
            lines.append("Top evidence-backed claims:")
            lines.extend(claims_preview)
        return "\n".join(lines)

    def _render_research_gaps(
        self,
        session: SessionState,
        brief_state: CompetitorBriefState | None,
    ) -> str:
        return "\n".join(f"- {gap}" for gap in self._identify_research_gaps(session, brief_state))

    def _identify_research_gaps(
        self,
        session: SessionState,
        brief_state: CompetitorBriefState | None,
    ) -> list[str]:
        if not (session.competitor or session.domain or brief_state):
            return ["No competitor or domain has been set yet."]

        if brief_state is None:
            if not (session.domain or session.competitor):
                return ["No competitor or domain has been set yet."]
            if not session.domain:
                return ["A company domain is still needed for live website, press, and social research."]
            return [
                "No research has been collected yet.",
                "Website positioning and pricing coverage is missing.",
                "Recent changes and announcement coverage is missing.",
                "Public paid-ad creative and CTA coverage is missing.",
                "Public social theme and reaction coverage is missing.",
            ]

        coverage = self._latest_source_statuses(brief_state)
        gaps: list[str] = []
        if not (session.domain or brief_state.domain):
            gaps.append("A company domain is still needed for live website, press, and social research.")
        if coverage.get("website") != "success":
            gaps.append("Website positioning and pricing coverage is missing or incomplete.")
        if coverage.get("press") != "success":
            gaps.append("Recent changes, launches, and announcement coverage is missing or incomplete.")
        if coverage.get("ads") != "success":
            gaps.append("Public paid-ad creative, CTA, and messaging coverage is missing or incomplete.")
        if coverage.get("social") != "success":
            gaps.append("Public social themes and public reaction coverage is missing or incomplete.")
        if not brief_state.claims:
            gaps.append("No evidence-backed claims have been collected yet.")
        if brief_state.synthesis:
            for signal in brief_state.synthesis.missing_signals:
                if signal not in gaps:
                    gaps.append(signal)
        return gaps or ["Coverage exists across the current live sources. Deeper follow-up can focus on pricing, positioning, recent changes, public ads, or public reaction."]

    def _latest_source_statuses(self, brief_state: CompetitorBriefState) -> dict[str, str]:
        latest_statuses: dict[str, str] = {}
        for summary in brief_state.source_summaries:
            source_name = summary.get("source_name")
            status = summary.get("collection_status")
            coverage_level = summary.get("coverage_level")
            if source_name and status:
                if status == "success" and coverage_level == "limited":
                    latest_statuses[source_name] = "limited"
                else:
                    latest_statuses[source_name] = status
        return latest_statuses

    def _render_source_findings(self, brief_state: CompetitorBriefState) -> list[str]:
        findings: list[str] = []
        for summary in brief_state.source_summaries[-4:]:
            source_name = summary.get("source_name", "unknown")
            confidence = summary.get("confidence", "unknown")
            coverage_level = summary.get("coverage_level", "unknown")
            key_findings = summary.get("key_findings") or []
            notable_gaps = summary.get("notable_gaps") or []
            summary_text = summary.get("summary", "")
            finding_line = f"- {source_name} [{confidence}, coverage={coverage_level}]: {summary_text}"
            if key_findings:
                finding_line += f" Findings: {' | '.join(key_findings[:2])}."
            if notable_gaps:
                finding_line += f" Gaps: {' | '.join(notable_gaps[:1])}."
            findings.append(finding_line)
        return findings

    def _build_collaborative_follow_up(
        self,
        *,
        competitor: str | None,
        domain: str | None,
        brief_state: CompetitorBriefState | None,
    ) -> str:
        target = competitor or domain or (brief_state.competitor if brief_state else None) or "this competitor"
        resolved_domain = domain or (brief_state.domain if brief_state else None)

        if not target or target == "this competitor":
            return "Which competitor or domain do you want analyzed first?"
        if not resolved_domain:
            return f"I can help, but I still need the company domain for {target}. Please provide something like `gusto.com`."

        coverage = self._latest_source_statuses(brief_state) if brief_state else {}
        has_website = coverage.get("website") == "success"
        has_press = coverage.get("press") == "success"
        has_ads = coverage.get("ads") == "success"
        has_social = coverage.get("social") == "success"

        if not has_website:
            return f"For {target}, should I start with website positioning and pricing, or is there a narrower area you want first?"
        if not has_press and not has_ads:
            return f"I have the website baseline for {target}. Should I check recent launches and announcements next, or public paid-ad messaging and CTAs?"
        if not has_press:
            return f"I have baseline positioning for {target}. Should I look for recent launches, announcements, and product updates next?"
        if not has_ads:
            return f"I have the website and recent-change baseline for {target}. Should I check public paid-ad messaging and CTAs next?"
        if not has_social:
            return f"I have website, recent-change, and paid-ad coverage for {target}. Should I check public social themes and reaction next?"
        return f"We have a baseline brief for {target}. Do you want to dig deeper into pricing, positioning, recent changes, paid ads, or public reaction?"

    def _summarize_source_issues(self, result: ResearchToolResult) -> list[str]:
        issues: list[str] = []
        for analysis in result.analyses:
            if analysis.collection_status == "blocked":
                issues.append(f"{analysis.source_name.title()} was blocked from this environment.")
            elif analysis.collection_status == "unavailable":
                issues.append(f"{analysis.source_name.title()} was unavailable for this run.")
            elif analysis.collection_status == "error":
                issues.append(f"{analysis.source_name.title()} returned an error during collection.")
            elif analysis.collection_status == "empty":
                issues.append(f"{analysis.source_name.title()} did not return useful public documents for this request.")
            elif analysis.metadata.get("coverage_level") == "limited":
                issues.append(f"{analysis.source_name.title()} returned limited coverage and should be treated as thin evidence.")
            elif not analysis.claims:
                issues.append(f"{analysis.source_name.title()} ran but returned thin evidence for this request.")
        return issues

    def _build_post_research_follow_up(
        self,
        result: ResearchToolResult,
        *,
        brief_state: CompetitorBriefState | None,
    ) -> str:
        blocked_or_thin = self._summarize_source_issues(result)
        if blocked_or_thin:
            source_names = self._limited_or_blocked_source_names(result)
            if source_names:
                source_clause = f" with {source_names}"
            else:
                source_clause = ""
            return (
                f"I hit some limits{source_clause}. Should I continue with the stronger sources I already have, "
                "or do you want to redirect the research angle?"
            )
        return self._build_collaborative_follow_up(
            competitor=result.request.competitor,
            domain=result.request.domain,
            brief_state=brief_state,
        )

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

    def _limited_or_blocked_source_names(self, result: ResearchToolResult) -> str:
        source_names: list[str] = []
        for analysis in result.analyses:
            is_limited = analysis.metadata.get("coverage_level") == "limited"
            is_problem_source = (
                analysis.collection_status in {"blocked", "unavailable", "error", "empty"}
                or is_limited
                or not analysis.claims
            )
            if is_problem_source and analysis.source_name not in source_names:
                source_names.append(analysis.source_name)
        return ", ".join(source_names)

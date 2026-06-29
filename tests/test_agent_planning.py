from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from igma_agent.agent import AgentDecision, ConversationalAgent
from igma_agent.models import SessionState, utc_now
from igma_agent.research.models import BriefSynthesis, Claim, CompetitorBriefState
from igma_agent.storage import SessionStore


class DummyClient:
    pass


class RecordingLLMService:
    def __init__(self, decision: AgentDecision) -> None:
        self._decision = decision
        self.last_user_input: str | None = None

    def generate_structured(self, **kwargs: object) -> AgentDecision:
        self.last_user_input = kwargs["user_input"]  # type: ignore[index]
        return self._decision


class AgentPlanningTests(unittest.TestCase):
    def test_planner_input_includes_persisted_brief_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            store.save_session(session)
            store.save_brief_state(
                session.session_id,
                CompetitorBriefState(
                    competitor="Acme",
                    domain="acme.com",
                    created_at=utc_now(),
                    updated_at=utc_now(),
                    latest_completed_at="2026-06-28T00:00:00Z",
                    research_goals=["Understand Acme pricing"],
                    focus_areas=["pricing"],
                    source_summaries=[
                        {
                            "source_name": "website",
                            "collection_status": "success",
                            "analyzed_at": "2026-06-28T00:00:00Z",
                            "summary": "Website analysis found 3 claims.",
                            "claim_count": 3,
                            "notes": [],
                        }
                    ],
                    synthesis=BriefSynthesis(
                        synthesized_at=utc_now(),
                        summary="Cross-source synthesis found 1 reinforcing signals, 0 contradictory signals, and 2 missing signals across 1 successful source(s).",
                        reinforcing_signals=["Pricing signals appear across website, press."],
                        missing_signals=["Social coverage is missing or incomplete."],
                    ),
                    claims=[
                        Claim(
                            claim_text="Simple pricing for small businesses.",
                            claim_category="pricing",
                            source_url="https://acme.com/pricing",
                            page_type="pricing",
                            supporting_snippet="Simple pricing for small businesses.",
                            confidence="high",
                            theme_tags=["pricing"],
                        )
                    ],
                ),
            )

            llm_service = RecordingLLMService(
                AgentDecision(
                    action="ask_user",
                    assistant_message="Should I check recent changes next?",
                )
            )
            agent = ConversationalAgent(DummyClient(), store, llm_service=llm_service)  # type: ignore[arg-type]

            agent._plan_next_action(session, "what should we do next?", [])

            self.assertIsNotNone(llm_service.last_user_input)
            self.assertIn("Persisted brief state:", llm_service.last_user_input)
            self.assertIn("Source coverage: website=success", llm_service.last_user_input)
            self.assertIn("Cross-source synthesis:", llm_service.last_user_input)
            self.assertIn("Simple pricing for small businesses.", llm_service.last_user_input)
            self.assertIn("Current research gaps:", llm_service.last_user_input)

    def test_broad_positioning_request_triggers_clarification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            decision = agent._fallback_decision(session, "Analyze Acme positioning", [])

            self.assertEqual(decision.action, "ask_user")
            self.assertIn("stated website positioning", decision.assistant_message)
            self.assertIn("recent positioning shift", decision.assistant_message)

    def test_recent_changes_request_uses_batched_baseline_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            decision = agent._fallback_decision(session, "What changed recently at Acme?", [])

            self.assertEqual(decision.action, "run_research")
            self.assertEqual(decision.preferred_sources, ["press", "website", "social"])

    def test_specific_positioning_request_uses_broader_marketing_source_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            decision = agent._fallback_decision(session, "Analyze Acme SMB positioning", [])

            self.assertEqual(decision.action, "run_research")
            self.assertEqual(decision.preferred_sources, ["website", "press", "social"])

    def test_follow_up_question_is_gap_driven_after_website_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            session = SessionState(
                session_id="session-test",
                competitor="Acme",
                domain="acme.com",
                model="gpt-4o-mini",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            store.save_session(session)
            store.save_brief_state(
                session.session_id,
                CompetitorBriefState(
                    competitor="Acme",
                    domain="acme.com",
                    created_at=utc_now(),
                    updated_at=utc_now(),
                    latest_completed_at=utc_now(),
                    source_summaries=[
                        {
                            "source_name": "website",
                            "collection_status": "success",
                            "analyzed_at": utc_now(),
                            "summary": "Website analysis found 4 claims.",
                            "claim_count": 4,
                            "notes": [],
                        }
                    ],
                ),
            )

            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            decision = agent._fallback_decision(session, "what next?", [])

            self.assertEqual(decision.action, "ask_user")
            self.assertIn("recent launches and announcements", decision.assistant_message)
            self.assertIn("paid-ad messaging and CTAs", decision.assistant_message)

    def test_research_reply_calls_out_blocked_source_and_redirects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            from igma_agent.research.models import AnalyzedSourceResult, ResearchReport, ResearchRequest, ResearchTarget, ResearchToolResult

            result = ResearchToolResult(
                request=ResearchRequest(
                    competitor="Acme",
                    domain="acme.com",
                    research_goal="Understand recent changes at Acme",
                    preferred_sources=["press", "website"],
                ),
                report=ResearchReport(
                    target=ResearchTarget.from_competitor("acme.com"),
                    created_at=utc_now(),
                    results=[],
                ),
                analyses=[
                    AnalyzedSourceResult(
                        source_name="press",
                        collection_status="blocked",
                        analyzed_at=utc_now(),
                        summary="Press/news analysis returned no recent-change claims.",
                    ),
                    AnalyzedSourceResult(
                        source_name="website",
                        collection_status="success",
                        analyzed_at=utc_now(),
                        summary="Website analysis found 2 claims.",
                        claims=[],
                    ),
                ],
                completed_at=utc_now(),
            )

            reply = agent._format_research_reply(
                result,
                json_path="runs/session/research.json",
                markdown_path="runs/session/research.md",
                brief_state=None,
            )

            self.assertIn("Source limitations:", reply)
            self.assertIn("Press was blocked from this environment.", reply)
            self.assertIn("continue with the stronger sources", reply)

    def test_research_reply_suggests_next_uncovered_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            brief_state = CompetitorBriefState(
                competitor="Acme",
                domain="acme.com",
                created_at=utc_now(),
                updated_at=utc_now(),
                latest_completed_at=utc_now(),
                source_summaries=[
                    {
                        "source_name": "website",
                        "collection_status": "success",
                        "analyzed_at": utc_now(),
                        "summary": "Website analysis found 2 claims.",
                        "claim_count": 2,
                        "notes": [],
                    }
                ],
            )

            from igma_agent.research.models import AnalyzedSourceResult, ResearchReport, ResearchRequest, ResearchTarget, ResearchToolResult

            result = ResearchToolResult(
                request=ResearchRequest(
                    competitor="Acme",
                    domain="acme.com",
                    research_goal="Understand Acme positioning",
                    preferred_sources=["website"],
                ),
                report=ResearchReport(
                    target=ResearchTarget.from_competitor("acme.com"),
                    created_at=utc_now(),
                    results=[],
                ),
                analyses=[
                    AnalyzedSourceResult(
                        source_name="website",
                        collection_status="success",
                        analyzed_at=utc_now(),
                        summary="Website analysis found 2 claims.",
                        metadata={"coverage_level": "limited"},
                    )
                ],
                completed_at=utc_now(),
            )

            reply = agent._format_research_reply(
                result,
                json_path="runs/session/research.json",
                markdown_path="runs/session/research.md",
                brief_state=brief_state,
            )

            self.assertIn("Next step:", reply)
            self.assertIn("with website", reply)
            self.assertIn("continue with the stronger sources", reply)

    def test_research_reply_includes_cross_source_synthesis_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SessionStore(Path(tmp_dir))
            agent = ConversationalAgent(DummyClient(), store, llm_service=None)  # type: ignore[arg-type]

            from igma_agent.research.models import (
                AnalyzedSourceResult,
                BriefSynthesis,
                ResearchReport,
                ResearchRequest,
                ResearchTarget,
                ResearchToolResult,
            )

            brief_state = CompetitorBriefState(
                competitor="Acme",
                domain="acme.com",
                created_at=utc_now(),
                updated_at=utc_now(),
                latest_completed_at=utc_now(),
                synthesis=BriefSynthesis(
                    synthesized_at=utc_now(),
                    summary="Cross-source synthesis found 1 reinforcing signals, 1 contradictory signals, and 2 missing signals across 2 successful source(s).",
                    reinforcing_signals=["The theme 'smb' is reinforced across ads, website."],
                    contradictory_signals=["Pricing/value messaging is present, but public reaction includes pricing pushback or confusion."],
                    missing_signals=["Press coverage is missing or incomplete."],
                ),
            )

            result = ResearchToolResult(
                request=ResearchRequest(
                    competitor="Acme",
                    domain="acme.com",
                    research_goal="Understand Acme messaging",
                    preferred_sources=["website", "social"],
                ),
                report=ResearchReport(
                    target=ResearchTarget.from_competitor("acme.com"),
                    created_at=utc_now(),
                    results=[],
                ),
                analyses=[
                    AnalyzedSourceResult(
                        source_name="website",
                        collection_status="success",
                        analyzed_at=utc_now(),
                        summary="Website analysis found 2 claims.",
                    )
                ],
                completed_at=utc_now(),
            )

            reply = agent._format_research_reply(
                result,
                json_path="runs/session/research.json",
                markdown_path="runs/session/research.md",
                brief_state=brief_state,
            )

            self.assertIn("Cross-source synthesis:", reply)
            self.assertIn("Reinforcing:", reply)
            self.assertIn("Contradictory:", reply)


if __name__ == "__main__":
    unittest.main()

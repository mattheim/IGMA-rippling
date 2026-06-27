from __future__ import annotations

from igma_agent.models import SessionState
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.prompts import build_bootstrap_message
from igma_agent.storage import SessionStore


class ConversationalAgent:
    def __init__(self, client: OpenAIModelClient, store: SessionStore) -> None:
        self._client = client
        self._store = store

    def ensure_opening(self, session: SessionState) -> str:
        if session.assistant_opening:
            return session.assistant_opening

        reply = self._client.respond(build_bootstrap_message(session.competitor))
        session.add_opening(reply.text, reply.response_id)
        self._store.save_session(session)
        return reply.text

    def reply(self, session: SessionState, user_message: str) -> str:
        reply = self._client.respond(
            user_message=user_message,
            previous_response_id=session.latest_response_id,
        )
        session.add_turn(user_message, reply.text, reply.response_id)
        self._store.save_session(session)
        return reply.text

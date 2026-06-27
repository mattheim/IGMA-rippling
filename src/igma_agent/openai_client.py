from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from igma_agent.prompts import BASELINE_SYSTEM_PROMPT


@dataclass(frozen=True)
class ModelReply:
    text: str
    response_id: str | None


class OpenAIModelClient:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def respond(
        self,
        user_message: str,
        previous_response_id: str | None = None,
    ) -> ModelReply:
        request: dict[str, Any] = {
            "model": self._model,
            "instructions": BASELINE_SYSTEM_PROMPT,
            "input": user_message,
            "store": True,
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id

        response = self._client.responses.create(**request)
        text = self._extract_text(response)
        if not text:
            raise RuntimeError("OpenAI returned an empty response.")

        return ModelReply(text=text, response_id=getattr(response, "id", None))

    def _extract_text(self, response: Any) -> str:
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        parts: list[str] = []
        for item in getattr(response, "output", []):
            for content in getattr(item, "content", []):
                text = getattr(content, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
                    continue

                value = getattr(text, "value", None)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())

        return "\n\n".join(parts).strip()

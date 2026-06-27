from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel


StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when a structured model response cannot be produced."""


@dataclass(frozen=True)
class TextGenerationResult:
    text: str
    response_id: str | None


class LLMService:
    def __init__(self, api_key: str, default_model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._default_model = default_model

    def generate_text(
        self,
        *,
        instructions: str,
        user_input: str,
        model: str | None = None,
        previous_response_id: str | None = None,
        store: bool = False,
    ) -> TextGenerationResult:
        request = {
            "model": model or self._default_model,
            "instructions": instructions,
            "input": user_input,
            "store": store,
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id

        response = self._client.responses.create(**request)
        text = self._extract_text(response)
        if not text:
            raise StructuredOutputError("Model returned an empty text response.")

        return TextGenerationResult(
            text=text,
            response_id=getattr(response, "id", None),
        )

    def generate_structured(
        self,
        *,
        instructions: str,
        user_input: str,
        response_model: type[StructuredModel],
        model: str | None = None,
    ) -> StructuredModel:
        response = self._client.responses.parse(
            model=model or self._default_model,
            instructions=instructions,
            input=user_input,
            text_format=response_model,
        )
        parsed = response.output_parsed
        if parsed is None:
            raise StructuredOutputError("Model returned no structured payload.")
        return parsed

    def _extract_text(self, response: object) -> str:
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

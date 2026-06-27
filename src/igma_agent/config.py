from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_RUNS_DIR = "runs"


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str
    openai_model: str
    runs_dir: Path


def load_config() -> AppConfig:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your shell or .env before running the CLI."
        )

    model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    runs_dir = Path(os.getenv("IGMA_RUNS_DIR", DEFAULT_RUNS_DIR)).expanduser()

    return AppConfig(
        openai_api_key=api_key,
        openai_model=model,
        runs_dir=runs_dir,
    )

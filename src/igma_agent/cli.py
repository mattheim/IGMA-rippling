from __future__ import annotations

import argparse
import textwrap

from igma_agent.agent import ConversationalAgent
from igma_agent.config import AppConfig, load_config
from igma_agent.models import SessionState
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.storage import SessionStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="igma-agent",
        description="Baseline conversational CLI shell for the IGMA assignment.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Start a new conversational session for a competitor.",
    )
    analyze_parser.add_argument("competitor", help="Competitor name or domain.")

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume a saved conversational session.",
    )
    resume_parser.add_argument("session_id", help="Saved session identifier.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config()
    store = SessionStore(config.runs_dir)
    client = OpenAIModelClient(config.openai_api_key, config.openai_model)
    agent = ConversationalAgent(client, store)

    try:
        if args.command == "analyze":
            session = store.create_session(args.competitor, config.openai_model)
        else:
            session = store.load_session(args.session_id)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    run_shell(session, agent, store, config)


def run_shell(
    session: SessionState,
    agent: ConversationalAgent,
    store: SessionStore,
    config: AppConfig,
) -> None:
    print_header(session, config)

    try:
        opening = agent.ensure_opening(session)
    except Exception as exc:
        raise SystemExit(f"Unable to start the conversation: {exc}") from exc

    print_message("assistant", opening)

    while True:
        try:
            user_input = input("you> ").strip()
        except EOFError:
            print("\nSession closed.")
            break
        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break

        if not user_input:
            continue

        if user_input in {"/exit", "exit", "quit"}:
            print("Session saved.")
            break

        if user_input == "/help":
            print_help()
            continue

        if user_input == "/status":
            print_status(session, store)
            continue

        try:
            assistant_reply = agent.reply(session, user_input)
        except Exception as exc:
            print(f"assistant> Request failed: {exc}\n")
            continue

        print_message("assistant", assistant_reply)


def print_header(session: SessionState, config: AppConfig) -> None:
    print(f"Session: {session.session_id}")
    print(f"Competitor: {session.competitor}")
    print(f"Model: {session.model}")
    print(f"Artifacts: {store_path(config.runs_dir, session.session_id)}")
    print("Type /help for commands.\n")


def print_help() -> None:
    print("Commands:")
    print("  /status  Show the current session summary")
    print("  /help    Show available commands")
    print("  /exit    Save and exit the session")


def print_status(session: SessionState, store: SessionStore) -> None:
    print(f"Session id: {session.session_id}")
    print(f"Competitor: {session.competitor}")
    print(f"Model: {session.model}")
    print(f"Turns: {len(session.turns)}")
    print(f"Updated: {session.updated_at}")
    print(f"Transcript: {store.session_dir(session.session_id) / 'transcript.md'}")


def print_message(role: str, content: str) -> None:
    wrapped = "\n".join(
        textwrap.fill(line, width=100) if line.strip() else ""
        for line in content.splitlines()
    )
    print(f"{role}> {wrapped}\n")


def store_path(runs_dir, session_id: str) -> str:
    return str(runs_dir / session_id)

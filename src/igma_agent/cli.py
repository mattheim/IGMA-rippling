from __future__ import annotations

import argparse
import textwrap

from igma_agent.agent import ConversationalAgent
from igma_agent.config import AppConfig, load_config
from igma_agent.models import SessionState
from igma_agent.openai_client import OpenAIModelClient
from igma_agent.research.tool import ResearchTool
from igma_agent.services import LLMService
from igma_agent.storage import SessionStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="igma-agent",
        description="Conversational CLI shell for the IGMA assignment.",
    )
    parser.add_argument(
        "args",
        nargs="*",
        help="Start a new session, optionally with an initial message, or use `resume <session-id>`.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    command, payload = resolve_cli_args(parser, args.args)

    config = load_config()
    store = SessionStore(config.runs_dir)
    client = OpenAIModelClient(config.openai_api_key, config.openai_model)
    llm_service = LLMService(
        api_key=config.openai_api_key,
        default_model=config.openai_model,
    )
    research_tool = ResearchTool(llm_service=llm_service)
    agent = ConversationalAgent(client, store, llm_service=llm_service, research_tool=research_tool)

    try:
        if command == "start":
            session = store.create_session(None, config.openai_model)
        else:
            session = store.load_session(payload)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    initial_user_message = payload if command == "start" else None
    run_shell(session, agent, store, config, initial_user_message=initial_user_message)


def resolve_cli_args(
    parser: argparse.ArgumentParser,
    raw_args: list[str],
) -> tuple[str, str | None]:
    if not raw_args:
        return "start", None

    if raw_args[0] == "resume":
        if len(raw_args) != 2:
            parser.error("`resume` requires exactly one session id.")
        return "resume", raw_args[1]

    if raw_args[0] == "analyze":
        return "start", " ".join(raw_args[1:]).strip() or None

    return "start", " ".join(raw_args).strip()


def run_shell(
    session: SessionState,
    agent: ConversationalAgent,
    store: SessionStore,
    config: AppConfig,
    initial_user_message: str | None = None,
) -> None:
    print_header(session, config)

    try:
        opening = agent.ensure_opening(session, status_callback=print_agent_status)
    except Exception as exc:
        raise SystemExit(f"Unable to start the conversation: {exc}") from exc

    print_message("assistant", opening)

    if initial_user_message:
        print_message("you", initial_user_message)
        try:
            assistant_reply = agent.reply(session, initial_user_message, status_callback=print_agent_status)
        except Exception as exc:
            print(f"<assistant> Request failed: {exc}\n")
            return
        print_message("assistant", assistant_reply)

    while True:
        try:
            user_input = input("<you> ").strip()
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

        lowered_input = user_input.lower()

        if lowered_input in {"/export", "/brief"}:
            try:
                assistant_reply = agent.export_brief(session, status_callback=print_agent_status)
            except Exception as exc:
                print(f"<assistant> Export failed: {exc}\n")
                continue
            print_message("assistant", assistant_reply)
            continue
        if lowered_input.startswith("/researchtool"):
            research_goal = user_input[len("/researchTool") :].strip()
            try:
                assistant_reply, _ = agent.run_research(
                    session,
                    research_goal,
                    status_callback=print_agent_status,
                )
            except Exception as exc:
                print(f"<assistant> Research failed: {exc}\n")
                continue

            print_message("assistant", assistant_reply)
            continue

        if lowered_input.startswith("/research"):
            research_goal = user_input[len("/research") :].strip()
            try:
                assistant_reply, _ = agent.run_research(
                    session,
                    research_goal,
                    status_callback=print_agent_status,
                )
            except Exception as exc:
                print(f"<assistant> Research failed: {exc}\n")
                continue

            print_message("assistant", assistant_reply)
            continue

        try:
            assistant_reply = agent.reply(session, user_input, status_callback=print_agent_status)
        except Exception as exc:
            print(f"<assistant> Request failed: {exc}\n")
            continue

        print_message("assistant", assistant_reply)


def print_header(session: SessionState, config: AppConfig) -> None:
    print(f"Session: {session.session_id}")
    print(f"Competitor: {session.competitor or 'not set yet'}")
    print(f"Domain: {session.domain or 'not set yet'}")
    print(f"Model: {session.model}")
    print(f"Artifacts: {store_path(config.runs_dir, session.session_id)}")
    print("Type /help for commands.\n")


def print_help() -> None:
    print("Commands:")
    print("  Start with `python -m igma_agent.cli` and then chat naturally")
    print("  Resume with `python -m igma_agent.cli resume <session-id>`")
    print("  /research <goal>  Run a website research pass for the active competitor")
    print("  /researchTool     Alias for /research")
    print("  /export or /brief Export the accumulated brief as Markdown and JSON")
    print("  /status  Show the current session summary")
    print("  /help    Show available commands")
    print("  /exit    Save and exit the session")


def print_status(session: SessionState, store: SessionStore) -> None:
    print(f"Session id: {session.session_id}")
    print(f"Competitor: {session.competitor or 'not set yet'}")
    print(f"Domain: {session.domain or 'not set yet'}")
    print(f"Model: {session.model}")
    print(f"Turns: {len(session.turns)}")
    print(f"Updated: {session.updated_at}")
    print(f"Transcript: {store.session_dir(session.session_id) / 'transcript.md'}")
    print(f"Brief state: {store.session_dir(session.session_id) / 'brief_state.json'}")


def print_message(role: str, content: str) -> None:
    wrapped = "\n".join(
        _wrap_cli_line(line) if line.strip() else ""
        for line in content.splitlines()
    )
    if role == "you":
        print(f"<you> {wrapped}\n")
        return
    if role == "assistant":
        print(f"<assistant> {wrapped}\n")
        return
    print(f"{role}> {wrapped}\n")


def print_agent_status(message: str) -> None:
    print(f"<status> {message}")


def store_path(runs_dir, session_id: str) -> str:
    return str(runs_dir / session_id)


def _wrap_cli_line(line: str) -> str:
    stripped = line.lstrip()
    indent = len(line) - len(stripped)
    prefix = " " * indent

    if stripped.startswith("- "):
        return textwrap.fill(
            stripped,
            width=100,
            initial_indent=prefix,
            subsequent_indent=prefix + "  ",
        )

    return textwrap.fill(
        stripped,
        width=100,
        initial_indent=prefix,
        subsequent_indent=prefix,
    )


if __name__ == "__main__":
    main()

# IGMA-rippling

Baseline conversational CLI shell for the Rippling International Growth Marketing assignment.

## Current scope
- OpenAI-powered conversational loop
- Persistent local sessions
- Resume support from the CLI
- No tools or web research yet

## Setup
1. Create a virtual environment.
2. Install the package:

```bash
pip install -e .
```

3. Set your environment variables in `.env` or your shell:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
```

## Run
Start a new session:

```bash
python -m igma_agent.cli analyze gusto.com
```

Resume an existing session:

```bash
python -m igma_agent.cli resume <session-id>
```

Available in-session commands:
- `/status`
- `/help`
- `/exit`

## Project structure
- `src/igma_agent/cli.py`: CLI entrypoint and interactive loop
- `src/igma_agent/agent.py`: baseline conversational agent
- `src/igma_agent/openai_client.py`: OpenAI Responses API wrapper
- `src/igma_agent/storage.py`: session persistence
- `src/igma_agent/models.py`: typed session models
- `src/igma_agent/prompts.py`: system and bootstrap prompts

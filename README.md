# IGMA-rippling

Baseline conversational CLI shell for the Rippling International Growth Marketing assignment.

## Current scope
- OpenAI-powered conversational loop
- Persistent local sessions
- Resume support from the CLI
- First research-layer scaffold for multi-source public collection
- Working website collector for homepage, product, and pricing-style pages
- Placeholder collectors for ads, social, and press/news

## Architecture
Baseline conversational shell overview:

![Baseline conversational shell architecture](./conversation_shell.png)

## Setup
1. Create a virtual environment.
2. Install the package:

```bash
pip install -e .
```

3. Install the Chromium browser used by the website collector:

```bash
python -m playwright install chromium
```

4. Set your environment variables in `.env` or your shell:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
```

## Run
Start a new session:

```bash
python -m igma_agent analyze
```

Natural conversational start also works:

```bash
python -m igma_agent
python -m igma_agent.cli
python -m igma_agent.cli Hello
```

Resume an existing session:

```bash
python -m igma_agent resume <session-id>
```

Direct module invocation also works:

```bash
python -m igma_agent.cli analyze
```

Available in-session commands:
- `/research <goal>`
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
- `src/igma_agent/research/`: research-layer models, collector interfaces, and source collectors
- `src/igma_agent/research_layer.py`: convenience entrypoint for the first collection pass

## Research layer
This step adds the first research subsystem for public-source collection.

- `website`: implemented with Playwright; collects the homepage and a few high-signal internal pages such as pricing and product pages
- `press`: placeholder
- `social`: placeholder
- `ads`: placeholder

The simplest current usage is importing `collect_research()` from `src/igma_agent/research_layer.py` and passing a domain such as `gusto.com`.

The conversational shell can also trigger the current research tool directly:

```text
/research pricing and SMB positioning
```

That command currently runs a website-focused research pass, saves JSON and Markdown artifacts in the active session directory, and prints a short claim summary back into the conversation. If the session has no competitor yet, tell the assistant which competitor or domain to analyze first.

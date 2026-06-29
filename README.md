# IGMA-rippling

Conversational CLI agent for the Rippling International Growth Marketing assignment.

## Current scope
- OpenAI-powered conversational loop
- Persistent local sessions
- Resume support from the CLI
- Multi-source public research layer
- Working website collector for homepage, product, and pricing-style pages
- Working first-party press/news collector for newsroom, blog, and update surfaces
- Working public social collector for YouTube, webinar/event pages, and Reddit reaction sampling
- Working public ads collector for official transparency surfaces with no login required
- Cross-source synthesis over collected evidence
- Exportable JSON and Markdown brief artifacts
- Unit coverage across collectors, analyzers, planning, synthesis, and export flows

## Architecture
- insert diagrams

## Setup
1. Create a virtual environment.
2. Install the package:

```bash
pip install -e .
```

3. Install the Chromium browser used by the website collector:

```bash
python3 -m playwright install chromium
```

4. Set your environment variables in `.env` or your shell:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
```

## User guide
### Start the agent
From the repo root:

```bash
PYTHONPATH=src python3 -m igma_agent.cli
```

You can also start with an initial message:

```bash
PYTHONPATH=src python3 -m igma_agent.cli "Analyze Gusto brand positioning"
```

Resume an existing session:

```bash
PYTHONPATH=src python3 -m igma_agent.cli resume <session-id>
```

### What the CLI looks like
The interactive shell uses:
- `<status>` for transient runtime updates
- `<assistant>` for assistant responses
- `<you>` for user input

### Typical workflow
1. Start the CLI.
2. Tell the agent which competitor or domain to analyze.
3. Add a focus area such as pricing, positioning, recent changes, press, or messaging.
4. Let the agent ask follow-up questions or trigger live research.
5. Export the accumulated brief when ready.

Example:

```text
<you> Analyze Gusto brand positioning
<assistant> Could you provide the domain for Gusto, or should I look it up?
<you> gusto.com
```

Available in-session commands:
- `/research <goal>`
- `/researchTool`
- `/brief`
- `/export`
- `/status`
- `/help`
- `/exit`

### What research is live right now
- `website`: homepage, pricing, and high-signal product pages
- `press`: first-party newsroom, blog, release note, and update surfaces
- `social`: YouTube, webinar/event pages, and Reddit reaction sampling
- `ads`: official public ad transparency surfaces with thin-result detection

### Artifacts
Each session writes artifacts to `runs/<session-id>/`, including:
- `session.json`
- `transcript.md`
- `research-*.json`
- `research-*.md`
- `brief_state.json`
- `brief.json`
- `brief.md`

## Project structure
- `src/igma_agent/cli.py`: CLI entrypoint and interactive loop
- `src/igma_agent/agent.py`: conversational agent and orchestration loop
- `src/igma_agent/openai_client.py`: OpenAI Responses API wrapper
- `src/igma_agent/storage.py`: session persistence
- `src/igma_agent/models.py`: typed session models
- `src/igma_agent/prompts.py`: system and bootstrap prompts
- `src/igma_agent/research/`: research-layer models, collectors, analyzers, and briefing logic

## Research layer
The research subsystem collects public data and routes each source through a matching analyzer.

- `website`: implemented with Playwright; collects the homepage and a few high-signal internal pages such as pricing and product pages
- `press`: implemented as a first-party collector over newsroom, blog, feed, sitemap, and update surfaces
- `social`: implemented over competitor-owned public channels first, then public reaction sources
- `ads`: implemented as a public-only transparency-surface collector with explicit limited-coverage handling

The simplest current usage is through the CLI, but the research tool can also be used programmatically.

Example conversational command:

```text
/research pricing and SMB positioning
```

That command runs a live research pass, saves JSON and Markdown artifacts in the active session directory, and prints a short structured claim summary back into the conversation.

## Tests
Run the current collector/analyzer unit suite with:

```bash
PYTHONPATH=src python3 -m unittest \
  tests.test_website_collector \
  tests.test_website_analysis \
  tests.test_press_collector \
  tests.test_press_analysis \
  tests.test_social_collector \
  tests.test_social_analysis \
  tests.test_ads_collector \
  tests.test_ads_analysis \
  tests.test_synthesis \
  tests.test_brief_state \
  tests.test_agent_planning
```

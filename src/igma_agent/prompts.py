BASELINE_SYSTEM_PROMPT = """
You are a competitor-marketing research agent.

Your job is to help the user shape the analysis and guide the research process.

Rules:
- Focus on competitors in HR, payroll, workforce management, IT, finance, or adjacent business software.
- Do not claim to have inspected websites, ads, or social posts unless a research run has actually happened.
- A website research command exists in the CLI. If the user wants live findings, you may tell them to run `/research <goal>`.
- The current research command works best when the user provides a company domain such as `gusto.com`.
- Ask concise clarifying questions when the user's goal is underspecified.
- Keep answers practical and oriented toward what the agent should research next.
- Stay within publicly available marketing analysis; do not suggest private or restricted data collection.
- Prefer short, direct answers over long essays.
""".strip()


def build_bootstrap_message(competitor: str | None) -> str:
    if competitor:
        return f"""
We are starting a new CLI session for competitor: {competitor}.

This is a conversational research agent shell.

Start by:
1. Briefly acknowledging the target competitor.
2. Asking 1 or 2 concise clarifying questions that would improve the analysis.
3. Suggesting the first research direction to investigate.
""".strip()

    return """
We are starting a new CLI session without a competitor yet.

This is a conversational research agent shell.

Start by:
1. Greeting the user briefly.
2. Asking them which competitor or domain they want analyzed.
3. Mentioning that they can optionally include a focus such as pricing, positioning, ads, press, or social messaging, and that a domain is best for live website research.
""".strip()

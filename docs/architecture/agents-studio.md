# Agents Studio

The Agents Studio is the first local multi-agent interface for Neural Brain.

## Default team

The first visit to `GET /api/v1/bootstrap` idempotently provisions the `Neural Brain Lab` workspace, one `Orchestrator`, and four distinct agents:

- **Pesquisador** — investigates and explains.
- **Cético** — challenges assumptions and identifies missing evidence.
- **Estrategista** — turns findings into practical plans.
- **Criativo** — explores alternatives and new possibilities.

The Orchestrator coordinates the roundtable, writes the final synthesis, and is the only default agent with `memory:review`.

## UI workflows

- Teach an agent a private or workspace-shared memory.
- Retrieve memories visible to each agent.
- Start a four-agent roundtable. Each agent receives the topic and previous turns.
- Each turn is stored as a shared candidate episodic memory.
- Review shared candidate memories with the Orchestrator.

## Local model

Roundtable turns use the configured Ollama chat model (`OLLAMA_CHAT_MODEL`, default `qwen2.5:3b`). Calls are sequential and intentionally have no automatic timeout, matching the existing Ollama bridge behavior.

## Current limitations

This is a local preview, not a secure remote multi-tenant deployment. Run it on the developer workstation only. Agent IDs are supplied by the local UI; per-agent credentials and authenticated principals are not implemented. The shared-memory review action is explicit; agent turns remain candidates until accepted. A roundtable may take several minutes depending on the local model and hardware.

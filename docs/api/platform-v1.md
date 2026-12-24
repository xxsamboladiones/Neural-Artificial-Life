# Neural Brain Platform API v1

The API exposes workspaces, agents, credentials, evidence, memories, relations, learning events and audit events through the existing loopback-only server.

All routes are under `/api/v1` and require authentication:

- Operator: `NEURAL_BRAIN_API_TOKEN` via `Authorization: Bearer <token>` or `x-neural-brain-token`.
- Agent: per-agent credential via `x-neural-brain-agent-token` or `Authorization: Bearer <agent_token>`. Agent tokens cannot assume another `agentId`.

Do not expose this preview server to a public network.

## Quick start

1. `POST /bootstrap` with the operator token creates the local lab idempotently and returns agent credentials once for agents that do not have one yet. `GET /bootstrap` is read-only and returns `{ needsBootstrap: true }` when empty.
2. `POST /workspaces/:workspaceId/agents` registers an agent and returns its credential once. `POST /workspaces/:workspaceId/agents/:agentId/credentials` rotates/issues another credential for owner/admin.
3. `POST /workspaces/:workspaceId/evidence` records provenance (`user`, `tool_result`, `document`, `external`, `model_output`, etc.).
4. `POST /workspaces/:workspaceId/memories` stores a memory. `agent_private` memories created by their owner are `accepted`; `workspace_shared` memories start as `candidate`.
5. `GET /workspaces/:workspaceId/memories` recalls visible memories. Candidates are excluded unless `includeCandidates=true`.
6. `PATCH /workspaces/:workspaceId/memories/:memoryId/review` accepts/rejects shared candidates. Accepting shared knowledge requires independent evidence (not only `model_output`/`agent_claim`). Owners can review their own private memories.
7. `GET .../memories/:memoryId/relations`, `GET .../memories/:memoryId/events` and `GET .../audit-events` expose graph lineage and governance.

Platform Memory is the multi-agent source of truth. The legacy `/api/chat` Neural Core remains local/single-tenant and is not the platform memory store.

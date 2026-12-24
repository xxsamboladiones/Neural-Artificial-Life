# Neural Brain Platform Foundation

## Purpose

This is the first platform boundary for a multi-agent memory product. The existing neural core remains the cognitive engine; this layer introduces platform concepts without coupling them to SQLite, HTTP, React, or a specific language model.

## Domain boundaries

- **Workspace** is the tenant boundary. Every persisted platform record belongs to exactly one workspace.
- **Agent** is an actor registered inside a workspace. Credentials and secrets are excluded from domain metadata.
- **Memory** is a durable knowledge item with a kind, scope, status, and evidence references.
- **Evidence** records where a claim came from. Provenance is not equivalent to truth.
- **MemoryRelation** connects two memories with an explicitly named relation. A graph path is not proof of a transitive fact.
- **Access policy** describes permissions. Enforcement belongs at the application/service boundary and must not trust caller-supplied roles or workspace IDs without authentication.

## Isolation invariants

1. Every repository query includes a workspace ID.
2. Agent-private memory is readable only by its owner unless an explicit future sharing grant is introduced.
3. Workspace-shared memory still requires the memory:read:shared permission.
4. An agent cannot create or relate memories in a workspace where it is not registered.
5. Evidence and relations must belong to the same workspace as their memory endpoints.
6. Candidate, accepted, rejected, and archived memories remain distinguishable; candidate knowledge is not silently promoted to fact.
7. Model output and an agent's own hypothesis cannot become independent evidence for that same hypothesis.

## Current implementation boundary

The platform now persists workspaces, agents, memberships, credentials, evidence, memories and relations in SQLite; exposes `/api/v1` with operator-token and per-agent credential authentication; enforces workspace/private/shared boundaries in the service and repositories; records audit and learning events; and keeps candidate knowledge out of default recall until reviewed with independent evidence. The legacy `/api/chat` Neural Core remains a local single-tenant engine and no longer learns assistant output as association.

## Planned implementation sequence

1. Add persistence adapters and migrations with workspace-scoped constraints.
2. Add application services for remember, recall, relate, and feedback, including authorization checks.
3. Add versioned API routes and per-agent credentials.
4. Add a TypeScript SDK and integration examples.
5. Add Neural Explorer with hypothesis, evidence, experiment lifecycle, and held-out evaluation.
6. Build Studio views over the same application services.

## Non-goals for this increment

- No automatic promotion of associations to facts.
- No cross-workspace memory search.
- No public network exposure of the current local server.
- No replacement of the existing SQLite store or neural core.

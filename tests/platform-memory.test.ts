import test from "node:test";
import assert from "node:assert/strict";
import Database from "better-sqlite3";
import { SqlitePlatformRepositories } from "../src/adapters/storage/sqlite/platform-repositories.js";
import { PlatformMemoryService } from "../src/platform/application/platform-memory-service.js";

// Regression coverage for workspace isolation, private ownership, evidence-gated review and orchestrator boundaries.
test("platform memory is persistent, workspace-scoped and private by default", async () => {
  const db = new Database(":memory:");
  const repositories = new SqlitePlatformRepositories(db);
  const service = new PlatformMemoryService(repositories);
  const now = new Date().toISOString();
  await service.createWorkspace({ id: "ws-a", name: "A", slug: "workspace-a", createdAt: now });
  await service.createWorkspace({ id: "ws-b", name: "B", slug: "workspace-b", createdAt: now });
  await service.registerAgent({ id: "agent-a", workspaceId: "ws-a", name: "Agent A", kind: "orchestrator", createdAt: now });
  await service.registerAgent({ id: "agent-b", workspaceId: "ws-a", name: "Agent B", createdAt: now });
  await service.registerAgent({ id: "agent-c", workspaceId: "ws-b", name: "Agent C", createdAt: now });

  const privateMemory = await service.remember({ workspaceId: "ws-a", agentId: "agent-a" }, { kind: "semantic", scope: "agent_private", content: "A memória privada de A" });
  const sharedMemory = await service.remember({ workspaceId: "ws-a", agentId: "agent-a" }, { kind: "semantic", scope: "workspace_shared", content: "Uma memória compartilhada" });

  assert.equal(privateMemory.status, "accepted", "memória privada do owner nasce aceita");
  assert.equal(sharedMemory.status, "candidate", "memória compartilhada nasce candidata");

  await assert.rejects(
    service.evaluate({ workspaceId: "ws-a", agentId: "agent-b" }, privateMemory.id, { status: "rejected" }),
    /dono/
  );
  await assert.rejects(
    service.evaluate({ workspaceId: "ws-a", agentId: "agent-a" }, sharedMemory.id, { status: "accepted" }),
    /evidência independente/
  );

  const evidence = await service.recordEvidence({ workspaceId: "ws-a", agentId: "agent-a" }, {
    sourceType: "user", sourceId: "operator-note", excerpt: "Fonte verificada pelo operador.",
  });
  await service.attachEvidence({ workspaceId: "ws-a", agentId: "agent-a" }, sharedMemory.id, evidence.id);
  await service.evaluate({ workspaceId: "ws-a", agentId: "agent-a" }, sharedMemory.id, { status: "accepted" });

  assert.deepEqual((await service.recall({ workspaceId: "ws-a", agentId: "agent-b" })).map((m) => m.id), [sharedMemory.id]);
  assert.deepEqual((await service.recall({ workspaceId: "ws-a", agentId: "agent-a" })).map((m) => m.id).sort(), [privateMemory.id, sharedMemory.id].sort());
  assert.deepEqual((await service.recall({ workspaceId: "ws-a", agentId: "agent-a" }, { includeCandidates: true })).map((m) => m.id).sort(), [privateMemory.id, sharedMemory.id].sort());
  assert.deepEqual(await service.recall({ workspaceId: "ws-b", agentId: "agent-c" }, { includeCandidates: true }), []);
  await assert.rejects(service.relate({ workspaceId: "ws-a", agentId: "agent-a" }, { sourceMemoryId: privateMemory.id, targetMemoryId: "not-in-workspace", relationType: "related_to" }), /mesmo workspace/);
  db.close();
});

test("candidate shared memories are not returned as accepted knowledge", async () => {
  const db = new Database(":memory:");
  const repositories = new SqlitePlatformRepositories(db);
  const service = new PlatformMemoryService(repositories);
  const now = new Date().toISOString();
  await service.createWorkspace({ id: "ws", name: "Test", slug: "test", createdAt: now });
  await service.registerAgent({ id: "a", workspaceId: "ws", name: "A", createdAt: now });
  await service.remember({ workspaceId: "ws", agentId: "a" }, { kind: "episodic", scope: "workspace_shared", content: "candidato compartilhado" });
  assert.equal((await service.recall({ workspaceId: "ws", agentId: "a" })).length, 0);
  assert.equal((await service.recall({ workspaceId: "ws", agentId: "a" }, { includeCandidates: true })).length, 1);
  db.close();
});


test("memory deletion is scoped and permission-checked", async () => {
  const db = new Database(":memory:");
  const repositories = new SqlitePlatformRepositories(db);
  const service = new PlatformMemoryService(repositories);
  const now = new Date().toISOString();
  await service.createWorkspace({ id: "ws-delete", name: "Delete", slug: "delete-test", createdAt: now });
  await service.registerAgent({ id: "admin", workspaceId: "ws-delete", name: "Orchestrator", kind: "orchestrator", createdAt: now });
  await service.registerAgent({ id: "owner", workspaceId: "ws-delete", name: "Owner", createdAt: now });
  await service.registerAgent({ id: "other", workspaceId: "ws-delete", name: "Other", createdAt: now });

  const privateMemory = await service.remember(
    { workspaceId: "ws-delete", agentId: "owner" },
    { kind: "episodic", scope: "agent_private", content: "Memória privada para apagar" }
  );
  const sharedMemory = await service.remember(
    { workspaceId: "ws-delete", agentId: "admin" },
    { kind: "episodic", scope: "workspace_shared", content: "Memória compartilhada para apagar" }
  );

  await assert.rejects(
    service.deleteMemory({ workspaceId: "ws-delete", agentId: "other" }, privateMemory.id),
    /não encontrada/
  );
  await service.deleteMemory({ workspaceId: "ws-delete", agentId: "owner" }, privateMemory.id);
  await service.deleteMemory({ workspaceId: "ws-delete", agentId: "admin" }, sharedMemory.id);

  assert.equal(await repositories.memories.getById("ws-delete", privateMemory.id), null);
  assert.equal(await repositories.memories.getById("ws-delete", sharedMemory.id), null);
  assert.equal((await repositories.agents.listByWorkspace("ws-delete")).length, 3, "apagar memórias não deve apagar agentes");
  assert.ok((await repositories.audit.list("ws-delete")).some((event) => event.action === "memory.delete"));
  db.close();
});

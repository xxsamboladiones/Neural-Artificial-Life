import type Database from "better-sqlite3";
import { membershipRoleForAgentKind, permissionsForAgentKind } from "../../../platform/domain/access.js";

const PLATFORM_SCHEMA_VERSION = "1";

function backfillPlatformData(db: Database.Database): void {
  const agents = db.prepare("SELECT id, workspace_id, kind, created_at FROM platform_agents").all() as Array<{
    id: string; workspace_id: string; kind: string; created_at: string;
  }>;
  const membershipInsert = db.prepare(`INSERT INTO platform_workspace_memberships
    (workspace_id, agent_id, role, permissions_json, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(workspace_id, agent_id) DO NOTHING`);
  for (const agent of agents) {
    const kind = (["assistant", "researcher", "worker", "orchestrator", "custom"] as const).includes(agent.kind as never)
      ? agent.kind as import("../../../platform/domain/agent.js").AgentKind
      : "custom";
    membershipInsert.run(
      agent.workspace_id,
      agent.id,
      membershipRoleForAgentKind(kind),
      JSON.stringify(permissionsForAgentKind(kind)),
      agent.created_at,
      agent.created_at
    );
  }

  // Dono da memória privada é a autoridade sobre ela; candidatas antigas deixam de ficar presas.
  db.prepare(`UPDATE platform_memories
    SET status = 'accepted'
    WHERE scope = 'agent_private' AND status = 'candidate' AND owner_agent_id IS NOT NULL
      AND EXISTS (
        SELECT 1 FROM platform_agents a
        WHERE a.workspace_id = platform_memories.workspace_id AND a.id = platform_memories.owner_agent_id
      )`).run();
}

/** Idempotent platform schema. Kept separate from BrainStore core migrations. */
export function ensurePlatformSchema(db: Database.Database): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS platform_workspaces (
      id TEXT PRIMARY KEY, name TEXT NOT NULL, slug TEXT NOT NULL UNIQUE,
      status TEXT NOT NULL, plan TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS platform_agents (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
      status TEXT NOT NULL, metadata TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
      last_seen_at TEXT, UNIQUE(workspace_id, id),
      FOREIGN KEY(workspace_id) REFERENCES platform_workspaces(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_platform_agents_workspace ON platform_agents(workspace_id);
    CREATE TABLE IF NOT EXISTS platform_evidence (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, source_type TEXT NOT NULL, source_id TEXT NOT NULL,
      submitted_by_agent_id TEXT, excerpt TEXT, source_uri TEXT, observed_at TEXT NOT NULL,
      recorded_at TEXT NOT NULL, reliability REAL, metadata TEXT NOT NULL,
      UNIQUE(workspace_id, id),
      FOREIGN KEY(workspace_id) REFERENCES platform_workspaces(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS platform_memories (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, owner_agent_id TEXT, kind TEXT NOT NULL,
      scope TEXT NOT NULL CHECK (scope IN ('agent_private','workspace_shared')),
      status TEXT NOT NULL CHECK (status IN ('candidate','accepted','rejected','archived')),
      content TEXT NOT NULL, content_type TEXT NOT NULL,
      evidence_ids TEXT NOT NULL, tags TEXT NOT NULL, metadata TEXT NOT NULL,
      created_at TEXT NOT NULL, updated_at TEXT NOT NULL, expires_at TEXT,
      UNIQUE(workspace_id, id),
      FOREIGN KEY(workspace_id) REFERENCES platform_workspaces(id) ON DELETE CASCADE,
      FOREIGN KEY(workspace_id, owner_agent_id) REFERENCES platform_agents(workspace_id, id),
      CHECK ((scope = 'agent_private' AND owner_agent_id IS NOT NULL) OR (scope = 'workspace_shared' AND owner_agent_id IS NULL))
    );
    CREATE INDEX IF NOT EXISTS idx_platform_memories_workspace_status ON platform_memories(workspace_id, status, created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_platform_memories_owner ON platform_memories(workspace_id, owner_agent_id, created_at DESC);
    CREATE TABLE IF NOT EXISTS platform_memory_relations (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, source_memory_id TEXT NOT NULL,
      relation_type TEXT NOT NULL, target_memory_id TEXT NOT NULL, evidence_ids TEXT NOT NULL,
      created_by_agent_id TEXT, created_at TEXT NOT NULL,
      FOREIGN KEY(workspace_id, source_memory_id) REFERENCES platform_memories(workspace_id, id) ON DELETE CASCADE,
      FOREIGN KEY(workspace_id, target_memory_id) REFERENCES platform_memories(workspace_id, id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_platform_relations_source ON platform_memory_relations(workspace_id, source_memory_id);
    CREATE TABLE IF NOT EXISTS platform_workspace_memberships (
      workspace_id TEXT NOT NULL, agent_id TEXT NOT NULL, role TEXT NOT NULL,
      permissions_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
      PRIMARY KEY(workspace_id, agent_id),
      FOREIGN KEY(workspace_id, agent_id) REFERENCES platform_agents(workspace_id, id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS platform_agent_credentials (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, agent_id TEXT NOT NULL,
      token_prefix TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
      created_at TEXT NOT NULL, last_used_at TEXT, revoked_at TEXT,
      FOREIGN KEY(workspace_id, agent_id) REFERENCES platform_agents(workspace_id, id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_platform_credentials_agent ON platform_agent_credentials(workspace_id, agent_id);
    CREATE TABLE IF NOT EXISTS platform_audit_events (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, actor_type TEXT NOT NULL, actor_id TEXT NOT NULL,
      action TEXT NOT NULL, target_type TEXT NOT NULL, target_id TEXT NOT NULL,
      payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
      FOREIGN KEY(workspace_id) REFERENCES platform_workspaces(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_platform_audit_workspace ON platform_audit_events(workspace_id, created_at DESC);
    CREATE TABLE IF NOT EXISTS platform_learning_events (
      id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, memory_id TEXT NOT NULL,
      event_type TEXT NOT NULL, actor_type TEXT NOT NULL, actor_id TEXT NOT NULL,
      evidence_ids_json TEXT NOT NULL, reason TEXT, created_at TEXT NOT NULL,
      FOREIGN KEY(workspace_id, memory_id) REFERENCES platform_memories(workspace_id, id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_platform_learning_memory ON platform_learning_events(workspace_id, memory_id, created_at DESC);
    CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
  `);
  backfillPlatformData(db);
  db.prepare("INSERT INTO schema_meta (key, value) VALUES ('platform_schema_version', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value").run(PLATFORM_SCHEMA_VERSION);
}

import type Database from "better-sqlite3";
import type { Agent, RegisterAgentInput } from "../../../platform/domain/agent.js";
import type { AgentMembership, MemoryPermission, WorkspaceRole } from "../../../platform/domain/access.js";
import type { AgentCredential, CreateAgentCredentialInput } from "../../../platform/domain/credentials.js";
import type { AuditEvent, LearningEvent, MemoryEventType, PlatformActorType } from "../../../platform/domain/events.js";
import type { Evidence } from "../../../platform/domain/evidence.js";
import type { MemoryRecord, MemoryRelation } from "../../../platform/domain/memory.js";
import type { Workspace, CreateWorkspaceInput } from "../../../platform/domain/workspace.js";
import type { AgentId, EvidenceId, MemoryId, WorkspaceId } from "../../../platform/domain/ids.js";
import type {
  AgentCredentialRecord,
  AgentCredentialRepository,
  AgentCredentialWithAgent,
  AgentRepository,
  AuditEventRepository,
  EvidenceRepository,
  LearningEventRepository,
  MemoryRepository,
  WorkspaceMembershipRepository,
  WorkspaceRepository,
} from "../../../platform/ports/index.js";
import type { MemoryQuery } from "../../../platform/ports/memory-repository.js";
import { ensurePlatformSchema } from "./platform-schema.js";

function parse<T>(value: string, fallback: T): T {
  try { return JSON.parse(value) as T; } catch { return fallback; }
}
function mapWorkspace(row: any): Workspace {
  return { id: row.id, name: row.name, slug: row.slug, status: row.status, plan: row.plan, createdAt: row.created_at, updatedAt: row.updated_at };
}
function mapAgent(row: any): Agent {
  return { id: row.id, workspaceId: row.workspace_id, name: row.name, kind: row.kind, status: row.status, metadata: parse(row.metadata, {}), createdAt: row.created_at, updatedAt: row.updated_at, ...(row.last_seen_at ? { lastSeenAt: row.last_seen_at } : {}) };
}
function mapMemory(row: any): MemoryRecord {
  return { id: row.id, workspaceId: row.workspace_id, ...(row.owner_agent_id ? { ownerAgentId: row.owner_agent_id } : {}),
    kind: row.kind, scope: row.scope, status: row.status, content: row.content, contentType: row.content_type,
    evidenceIds: parse(row.evidence_ids, []), tags: parse(row.tags, []), metadata: parse(row.metadata, {}),
    createdAt: row.created_at, updatedAt: row.updated_at, ...(row.expires_at ? { expiresAt: row.expires_at } : {}) };
}
function mapEvidence(row: any): Evidence {
  return { id: row.id, workspaceId: row.workspace_id, sourceType: row.source_type, sourceId: row.source_id,
    ...(row.submitted_by_agent_id ? { submittedByAgentId: row.submitted_by_agent_id } : {}),
    ...(row.excerpt ? { excerpt: row.excerpt } : {}), ...(row.source_uri ? { sourceUri: row.source_uri } : {}),
    observedAt: row.observed_at, recordedAt: row.recorded_at,
    ...(row.reliability === null ? {} : { reliability: row.reliability }), metadata: parse(row.metadata, {}) };
}
function mapMembership(row: any): AgentMembership {
  return { workspaceId: row.workspace_id, agentId: row.agent_id, role: row.role as WorkspaceRole,
    permissions: parse<MemoryPermission[]>(row.permissions_json, []), createdAt: row.created_at, updatedAt: row.updated_at };
}
function mapCredential(row: any): AgentCredentialRecord {
  return { id: row.id, workspaceId: row.workspace_id, agentId: row.agent_id, tokenPrefix: row.token_prefix,
    tokenHash: row.token_hash, createdAt: row.created_at,
    ...(row.last_used_at ? { lastUsedAt: row.last_used_at } : {}), ...(row.revoked_at ? { revokedAt: row.revoked_at } : {}) };
}
function mapAudit(row: any): AuditEvent {
  return { id: row.id, workspaceId: row.workspace_id, actorType: row.actor_type as PlatformActorType, actorId: row.actor_id,
    action: row.action, targetType: row.target_type, targetId: row.target_id, payload: parse(row.payload_json, {}), createdAt: row.created_at };
}
function mapLearning(row: any): LearningEvent {
  return { id: row.id, workspaceId: row.workspace_id, memoryId: row.memory_id, eventType: row.event_type as MemoryEventType,
    actorType: row.actor_type as PlatformActorType, actorId: row.actor_id, evidenceIds: parse(row.evidence_ids_json, []),
    ...(row.reason ? { reason: row.reason } : {}), createdAt: row.created_at };
}

export class SqliteWorkspaceRepository implements WorkspaceRepository {
  constructor(private readonly db: Database.Database) {}
  async create(input: CreateWorkspaceInput): Promise<Workspace> {
    const workspace: Workspace = { ...input, status: "active", plan: input.plan ?? "local", updatedAt: input.createdAt };
    this.db.prepare("INSERT INTO platform_workspaces (id,name,slug,status,plan,created_at,updated_at) VALUES (@id,@name,@slug,@status,@plan,@createdAt,@updatedAt)").run(workspace);
    return workspace;
  }
  async getById(id: WorkspaceId): Promise<Workspace | null> {
    const row = this.db.prepare("SELECT * FROM platform_workspaces WHERE id=?").get(id) as any;
    return row ? mapWorkspace(row) : null;
  }
  async getBySlug(slug: string): Promise<Workspace | null> {
    const row = this.db.prepare("SELECT * FROM platform_workspaces WHERE slug=?").get(slug) as any;
    return row ? mapWorkspace(row) : null;
  }
  async update(workspace: Workspace): Promise<void> {
    this.db.prepare("UPDATE platform_workspaces SET name=?,slug=?,status=?,plan=?,updated_at=? WHERE id=?").run(workspace.name, workspace.slug, workspace.status, workspace.plan, workspace.updatedAt, workspace.id);
  }
}

export class SqliteAgentRepository implements AgentRepository {
  constructor(private readonly db: Database.Database) {}
  async register(input: RegisterAgentInput): Promise<Agent> {
    const agent: Agent = { ...input, kind: input.kind ?? "custom", status: "active", metadata: input.metadata ?? {}, updatedAt: input.createdAt };
    this.db.prepare("INSERT INTO platform_agents (id,workspace_id,name,kind,status,metadata,created_at,updated_at) VALUES (@id,@workspaceId,@name,@kind,@status,@metadata,@createdAt,@updatedAt)").run({ ...agent, metadata: JSON.stringify(agent.metadata) });
    return agent;
  }
  async getById(workspaceId: WorkspaceId, agentId: AgentId): Promise<Agent | null> {
    const row = this.db.prepare("SELECT * FROM platform_agents WHERE workspace_id=? AND id=?").get(workspaceId, agentId) as any;
    return row ? mapAgent(row) : null;
  }
  async listByWorkspace(workspaceId: WorkspaceId): Promise<Agent[]> {
    return (this.db.prepare("SELECT * FROM platform_agents WHERE workspace_id=? ORDER BY created_at").all(workspaceId) as any[]).map(mapAgent);
  }
  async update(agent: Agent): Promise<void> {
    this.db.prepare("UPDATE platform_agents SET name=?,kind=?,status=?,metadata=?,updated_at=?,last_seen_at=? WHERE workspace_id=? AND id=?").run(agent.name, agent.kind, agent.status, JSON.stringify(agent.metadata), agent.updatedAt, agent.lastSeenAt ?? null, agent.workspaceId, agent.id);
  }
}

export class SqliteEvidenceRepository implements EvidenceRepository {
  constructor(private readonly db: Database.Database) {}
  async create(evidence: Evidence): Promise<Evidence> {
    this.db.prepare("INSERT INTO platform_evidence (id,workspace_id,source_type,source_id,submitted_by_agent_id,excerpt,source_uri,observed_at,recorded_at,reliability,metadata) VALUES (@id,@workspaceId,@sourceType,@sourceId,@submittedByAgentId,@excerpt,@sourceUri,@observedAt,@recordedAt,@reliability,@metadata)").run({ ...evidence, submittedByAgentId: evidence.submittedByAgentId ?? null, excerpt: evidence.excerpt ?? null, sourceUri: evidence.sourceUri ?? null, reliability: evidence.reliability ?? null, metadata: JSON.stringify(evidence.metadata) });
    return evidence;
  }
  async getById(workspaceId: WorkspaceId, evidenceId: EvidenceId): Promise<Evidence | null> {
    const row = this.db.prepare("SELECT * FROM platform_evidence WHERE workspace_id=? AND id=?").get(workspaceId, evidenceId) as any;
    return row ? mapEvidence(row) : null;
  }
  async listByIds(workspaceId: WorkspaceId, evidenceIds: EvidenceId[]): Promise<Evidence[]> {
    if (!evidenceIds.length) return [];
    const rows = this.db.prepare(`SELECT * FROM platform_evidence WHERE workspace_id=? AND id IN (${evidenceIds.map(() => "?").join(",")})`).all(workspaceId, ...evidenceIds) as any[];
    return rows.map(mapEvidence);
  }
}

export class SqliteMemoryRepository implements MemoryRepository {
  constructor(private readonly db: Database.Database) {}
  async create(memory: MemoryRecord): Promise<MemoryRecord> {
    this.db.prepare(`INSERT INTO platform_memories (id,workspace_id,owner_agent_id,kind,scope,status,content,content_type,evidence_ids,tags,metadata,created_at,updated_at,expires_at)
      VALUES (@id,@workspaceId,@ownerAgentId,@kind,@scope,@status,@content,@contentType,@evidenceIds,@tags,@metadata,@createdAt,@updatedAt,@expiresAt)`).run({
      ...memory, ownerAgentId: memory.ownerAgentId ?? null, evidenceIds: JSON.stringify(memory.evidenceIds),
      tags: JSON.stringify(memory.tags), metadata: JSON.stringify(memory.metadata), expiresAt: memory.expiresAt ?? null,
    });
    return memory;
  }
  async getById(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<MemoryRecord | null> {
    const row = this.db.prepare("SELECT * FROM platform_memories WHERE workspace_id=? AND id=?").get(workspaceId, memoryId) as any;
    return row ? mapMemory(row) : null;
  }
  async search(query: MemoryQuery): Promise<MemoryRecord[]> {
    const clauses = ["workspace_id = ?", "(scope = 'workspace_shared' OR owner_agent_id = ?)", "(expires_at IS NULL OR expires_at > ?)"];
    const values: string[] = [query.workspaceId, query.requestingAgentId, new Date().toISOString()];
    const addIn = (column: string, items?: string[]) => {
      if (items?.length) { clauses.push(`${column} IN (${items.map(() => "?").join(",")})`); values.push(...items); }
    };
    addIn("kind", query.kinds); addIn("status", query.statuses); addIn("scope", query.scopes);
    if (query.tags?.length) {
      clauses.push(`EXISTS (SELECT 1 FROM json_each(platform_memories.tags) je WHERE je.value IN (${query.tags.map(() => "?").join(",")}))`);
      values.push(...query.tags);
    }
    if (query.text) { clauses.push("content LIKE ?"); values.push(`%${query.text}%`); }
    if (query.before) { clauses.push("created_at < ?"); values.push(query.before); }
    const limit = Math.min(100, Math.max(1, query.limit ?? 20));
    const rows = this.db.prepare(`SELECT * FROM platform_memories WHERE ${clauses.join(" AND ")} ORDER BY created_at DESC LIMIT ?`).all(...values, limit) as any[];
    return rows.map(mapMemory);
  }
  async update(memory: MemoryRecord): Promise<void> {
    this.db.prepare("UPDATE platform_memories SET status=?,content=?,evidence_ids=?,tags=?,metadata=?,updated_at=?,expires_at=? WHERE workspace_id=? AND id=?").run(memory.status, memory.content, JSON.stringify(memory.evidenceIds), JSON.stringify(memory.tags), JSON.stringify(memory.metadata), memory.updatedAt, memory.expiresAt ?? null, memory.workspaceId, memory.id);
  }
  async delete(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<void> {
    this.db.prepare("DELETE FROM platform_memories WHERE workspace_id=? AND id=?").run(workspaceId, memoryId);
  }
  async createRelation(relation: MemoryRelation): Promise<MemoryRelation> {
    this.db.prepare("INSERT INTO platform_memory_relations (id,workspace_id,source_memory_id,relation_type,target_memory_id,evidence_ids,created_by_agent_id,created_at) VALUES (@id,@workspaceId,@sourceMemoryId,@relationType,@targetMemoryId,@evidenceIds,@createdByAgentId,@createdAt)").run({ ...relation, evidenceIds: JSON.stringify(relation.evidenceIds), createdByAgentId: relation.createdByAgentId ?? null });
    return relation;
  }
  async listRelations(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<MemoryRelation[]> {
    const rows = this.db.prepare("SELECT * FROM platform_memory_relations WHERE workspace_id=? AND (source_memory_id=? OR target_memory_id=?) ORDER BY created_at DESC").all(workspaceId, memoryId, memoryId) as any[];
    return rows.map((row) => ({ id: row.id, workspaceId: row.workspace_id, sourceMemoryId: row.source_memory_id, relationType: row.relation_type, targetMemoryId: row.target_memory_id, evidenceIds: parse(row.evidence_ids, []), ...(row.created_by_agent_id ? { createdByAgentId: row.created_by_agent_id } : {}), createdAt: row.created_at }));
  }
}

export class SqliteWorkspaceMembershipRepository implements WorkspaceMembershipRepository {
  constructor(private readonly db: Database.Database) {}
  async get(workspaceId: WorkspaceId, agentId: AgentId): Promise<AgentMembership | null> {
    const row = this.db.prepare("SELECT * FROM platform_workspace_memberships WHERE workspace_id=? AND agent_id=?").get(workspaceId, agentId) as any;
    return row ? mapMembership(row) : null;
  }
  async upsert(membership: AgentMembership): Promise<AgentMembership> {
    this.db.prepare(`INSERT INTO platform_workspace_memberships (workspace_id,agent_id,role,permissions_json,created_at,updated_at)
      VALUES (@workspaceId,@agentId,@role,@permissionsJson,@createdAt,@updatedAt)
      ON CONFLICT(workspace_id, agent_id) DO UPDATE SET role=excluded.role, permissions_json=excluded.permissions_json, updated_at=excluded.updated_at`).run({ ...membership, permissionsJson: JSON.stringify(membership.permissions) });
    return membership;
  }
  async listByWorkspace(workspaceId: WorkspaceId): Promise<AgentMembership[]> {
    return (this.db.prepare("SELECT * FROM platform_workspace_memberships WHERE workspace_id=? ORDER BY created_at").all(workspaceId) as any[]).map(mapMembership);
  }
}

export class SqliteAgentCredentialRepository implements AgentCredentialRepository {
  constructor(private readonly db: Database.Database) {}
  async create(input: CreateAgentCredentialInput): Promise<AgentCredentialRecord> {
    const credential: AgentCredentialRecord = { id: input.id, workspaceId: input.workspaceId, agentId: input.agentId,
      tokenPrefix: input.tokenPrefix, tokenHash: input.tokenHash, createdAt: input.createdAt };
    this.db.prepare("INSERT INTO platform_agent_credentials (id,workspace_id,agent_id,token_prefix,token_hash,created_at) VALUES (@id,@workspaceId,@agentId,@tokenPrefix,@tokenHash,@createdAt)").run(credential);
    return credential;
  }
  async findByTokenHash(tokenHash: string): Promise<AgentCredentialWithAgent | null> {
    const row = this.db.prepare("SELECT * FROM platform_agent_credentials WHERE token_hash=? AND revoked_at IS NULL").get(tokenHash) as any;
    if (!row) return null;
    const agentRow = this.db.prepare("SELECT * FROM platform_agents WHERE workspace_id=? AND id=?").get(row.workspace_id, row.agent_id) as any;
    if (!agentRow) return null;
    return { credential: mapCredential(row), agent: mapAgent(agentRow) };
  }
  async listByWorkspace(workspaceId: WorkspaceId): Promise<AgentCredentialRecord[]> {
    return (this.db.prepare("SELECT * FROM platform_agent_credentials WHERE workspace_id=? ORDER BY created_at").all(workspaceId) as any[]).map(mapCredential);
  }
  async touchLastUsed(workspaceId: WorkspaceId, agentId: AgentId): Promise<void> {
    this.db.prepare("UPDATE platform_agent_credentials SET last_used_at=? WHERE workspace_id=? AND agent_id=? AND revoked_at IS NULL").run(new Date().toISOString(), workspaceId, agentId);
  }
  async revoke(workspaceId: WorkspaceId, agentId: AgentId): Promise<void> {
    this.db.prepare("UPDATE platform_agent_credentials SET revoked_at=? WHERE workspace_id=? AND agent_id=? AND revoked_at IS NULL").run(new Date().toISOString(), workspaceId, agentId);
  }
}

export class SqliteAuditEventRepository implements AuditEventRepository {
  constructor(private readonly db: Database.Database) {}
  async record(event: AuditEvent): Promise<AuditEvent> {
    this.db.prepare("INSERT INTO platform_audit_events (id,workspace_id,actor_type,actor_id,action,target_type,target_id,payload_json,created_at) VALUES (@id,@workspaceId,@actorType,@actorId,@action,@targetType,@targetId,@payloadJson,@createdAt)").run({ ...event, payloadJson: JSON.stringify(event.payload) });
    return event;
  }
  async list(workspaceId: WorkspaceId, limit = 100): Promise<AuditEvent[]> {
    return (this.db.prepare("SELECT * FROM platform_audit_events WHERE workspace_id=? ORDER BY created_at DESC LIMIT ?").all(workspaceId, Math.min(500, Math.max(1, limit))) as any[]).map(mapAudit);
  }
}

export class SqliteLearningEventRepository implements LearningEventRepository {
  constructor(private readonly db: Database.Database) {}
  async record(event: Omit<LearningEvent, "id" | "createdAt"> & { id?: string; createdAt?: string }): Promise<LearningEvent> {
    const record: LearningEvent = { ...event, id: event.id ?? crypto.randomUUID(), createdAt: event.createdAt ?? new Date().toISOString() };
    this.db.prepare("INSERT INTO platform_learning_events (id,workspace_id,memory_id,event_type,actor_type,actor_id,evidence_ids_json,reason,created_at) VALUES (@id,@workspaceId,@memoryId,@eventType,@actorType,@actorId,@evidenceIdsJson,@reason,@createdAt)").run({ ...record, evidenceIdsJson: JSON.stringify(record.evidenceIds), reason: record.reason ?? null });
    return record;
  }
  async listByMemory(workspaceId: WorkspaceId, memoryId: MemoryId, limit = 100): Promise<LearningEvent[]> {
    return (this.db.prepare("SELECT * FROM platform_learning_events WHERE workspace_id=? AND memory_id=? ORDER BY created_at DESC LIMIT ?").all(workspaceId, memoryId, Math.min(500, Math.max(1, limit))) as any[]).map(mapLearning);
  }
  async listByWorkspace(workspaceId: WorkspaceId, limit = 100): Promise<LearningEvent[]> {
    return (this.db.prepare("SELECT * FROM platform_learning_events WHERE workspace_id=? ORDER BY created_at DESC LIMIT ?").all(workspaceId, Math.min(500, Math.max(1, limit))) as any[]).map(mapLearning);
  }
}

export class SqlitePlatformRepositories {
  readonly workspaces: SqliteWorkspaceRepository;
  readonly agents: SqliteAgentRepository;
  readonly memories: SqliteMemoryRepository;
  readonly evidence: SqliteEvidenceRepository;
  readonly memberships: SqliteWorkspaceMembershipRepository;
  readonly credentials: SqliteAgentCredentialRepository;
  readonly audit: SqliteAuditEventRepository;
  readonly learning: SqliteLearningEventRepository;
  constructor(db: Database.Database) {
    db.pragma("foreign_keys = ON");
    ensurePlatformSchema(db);
    this.workspaces = new SqliteWorkspaceRepository(db);
    this.agents = new SqliteAgentRepository(db);
    this.memories = new SqliteMemoryRepository(db);
    this.evidence = new SqliteEvidenceRepository(db);
    this.memberships = new SqliteWorkspaceMembershipRepository(db);
    this.credentials = new SqliteAgentCredentialRepository(db);
    this.audit = new SqliteAuditEventRepository(db);
    this.learning = new SqliteLearningEventRepository(db);
  }
}

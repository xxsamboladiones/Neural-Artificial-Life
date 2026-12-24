import { createHash, randomBytes, randomUUID } from "node:crypto";
import type { Agent, RegisterAgentInput } from "../domain/agent.js";
import type { AgentMembership } from "../domain/access.js";
import { canAccessPrivateMemory, canAccessSharedMemory, membershipRoleForAgentKind, permissionsForAgentKind } from "../domain/access.js";
import type { AgentCredential } from "../domain/credentials.js";
import type { AuditEvent, LearningEvent, PlatformActorType } from "../domain/events.js";
import type { Evidence, EvidenceSourceType } from "../domain/evidence.js";
import type { MemoryRecord, MemoryRelation, CreateMemoryInput } from "../domain/memory.js";
import type { Workspace, CreateWorkspaceInput } from "../domain/workspace.js";
import type { AgentId, EvidenceId, MemoryId, WorkspaceId } from "../domain/ids.js";
import type {
  AgentCredentialRepository,
  AgentRepository,
  AuditEventRepository,
  EvidenceRepository,
  LearningEventRepository,
  MemoryRepository,
  WorkspaceMembershipRepository,
  WorkspaceRepository,
} from "../ports/index.js";

export interface PlatformActor { workspaceId: WorkspaceId; agentId: AgentId; }
export interface RememberInput {
  kind: MemoryRecord["kind"];
  scope: MemoryRecord["scope"];
  content: string;
  contentType?: "text" | "json";
  evidenceIds?: EvidenceId[];
  tags?: string[];
  metadata?: Record<string, string | number | boolean>;
}
export interface RecallInput {
  text?: string;
  kinds?: MemoryRecord["kind"][];
  scopes?: MemoryRecord["scope"][];
  tags?: string[];
  includeCandidates?: boolean;
  limit?: number;
  before?: string;
}
export interface RelateInput {
  sourceMemoryId: MemoryId;
  targetMemoryId: MemoryId;
  relationType: string;
  evidenceIds?: EvidenceId[];
}
export interface ReviewInput { status: "accepted" | "rejected"; }
export interface RecordEvidenceInput {
  sourceType: EvidenceSourceType;
  sourceId: string;
  excerpt?: string;
  sourceUri?: string;
  observedAt?: string;
  reliability?: number;
  metadata?: Record<string, string | number | boolean>;
}
export type RecalledMemory = MemoryRecord & { matchScore?: number; viaRelation?: string };
export interface IssuedAgentCredential { credential: AgentCredential; token: string; }

const EVIDENCE_SOURCE_TYPES = new Set<EvidenceSourceType>([
  "user", "agent", "agent_claim", "tool", "tool_result", "document", "external", "model_output", "imported",
]);
const INDEPENDENT_EVIDENCE_SOURCES = new Set<EvidenceSourceType>([
  "user", "tool", "tool_result", "document", "external", "imported",
]);

function hashToken(token: string): string {
  return createHash("sha256").update(token).digest("hex");
}
function publicCredential(credential: { id: string; workspaceId: WorkspaceId; agentId: AgentId; tokenPrefix: string; createdAt: string; lastUsedAt?: string; revokedAt?: string }): AgentCredential {
  return { id: credential.id, workspaceId: credential.workspaceId, agentId: credential.agentId, tokenPrefix: credential.tokenPrefix, createdAt: credential.createdAt, ...(credential.lastUsedAt ? { lastUsedAt: credential.lastUsedAt } : {}), ...(credential.revokedAt ? { revokedAt: credential.revokedAt } : {}) };
}

export class PlatformMemoryService {
  constructor(
    private readonly repositories: {
      workspaces: WorkspaceRepository;
      agents: AgentRepository;
      memories: MemoryRepository;
      evidence: EvidenceRepository;
      memberships: WorkspaceMembershipRepository;
      credentials: AgentCredentialRepository;
      audit: AuditEventRepository;
      learning: LearningEventRepository;
    }
  ) {}

  private async audit(actorType: PlatformActorType, actorId: string, workspaceId: WorkspaceId, action: string, targetType: string, targetId: string, payload: Record<string, string | number | boolean> = {}): Promise<void> {
    await this.repositories.audit.record({
      id: randomUUID(), workspaceId, actorType, actorId, action, targetType, targetId,
      payload, createdAt: new Date().toISOString(),
    });
  }

  private async learningEvent(actorType: PlatformActorType, actorId: string, workspaceId: WorkspaceId, memoryId: MemoryId, eventType: LearningEvent["eventType"], evidenceIds: EvidenceId[] = [], reason?: string): Promise<void> {
    await this.repositories.learning.record({
      workspaceId, memoryId, eventType, actorType, actorId, evidenceIds,
      ...(reason ? { reason } : {}),
    });
  }

  async createWorkspace(input: CreateWorkspaceInput): Promise<Workspace> {
    return this.repositories.workspaces.create(input);
  }

  async registerAgent(input: RegisterAgentInput): Promise<Agent> {
    const workspace = await this.repositories.workspaces.getById(input.workspaceId);
    if (!workspace || workspace.status !== "active") throw new Error("Workspace inexistente ou inativo.");
    const agent = await this.repositories.agents.register(input);
    const kind = agent.kind;
    const membership: AgentMembership = {
      workspaceId: agent.workspaceId,
      agentId: agent.id,
      role: membershipRoleForAgentKind(kind),
      permissions: permissionsForAgentKind(kind),
      createdAt: agent.createdAt,
      updatedAt: agent.updatedAt,
    };
    await this.repositories.memberships.upsert(membership);
    return agent;
  }

  private async actor(actor: PlatformActor): Promise<{ agent: Agent; membership: AgentMembership; policy: { workspaceId: WorkspaceId; agentId: AgentId; permissions: AgentMembership["permissions"] } }> {
    const workspace = await this.repositories.workspaces.getById(actor.workspaceId);
    if (!workspace || workspace.status !== "active") throw new Error("Workspace inexistente ou inativo.");
    const agent = await this.repositories.agents.getById(actor.workspaceId, actor.agentId);
    if (!agent || agent.status !== "active") throw new Error("Agente inexistente, desativado ou revogado.");
    const membership = await this.repositories.memberships.get(actor.workspaceId, agent.id);
    if (!membership || membership.workspaceId !== actor.workspaceId || membership.agentId !== agent.id) {
      throw new Error("Agente não é membro ativo deste workspace.");
    }
    return { agent, membership, policy: { workspaceId: actor.workspaceId, agentId: agent.id, permissions: membership.permissions } };
  }

  private canSee(memory: MemoryRecord, agent: Agent, permissions: AgentMembership["permissions"]): boolean {
    if (memory.scope === "workspace_shared") return canAccessSharedMemory({ workspaceId: memory.workspaceId, agentId: agent.id, permissions });
    return memory.ownerAgentId === agent.id && canAccessPrivateMemory({ workspaceId: memory.workspaceId, agentId: agent.id, permissions }, agent.id);
  }

  async remember(actor: PlatformActor, input: RememberInput): Promise<MemoryRecord> {
    const { agent, policy } = await this.actor(actor);
    if (!policy.permissions.includes("memory:write")) throw new Error("Permissão memory:write necessária.");
    const content = typeof input.content === "string" ? input.content.trim() : "";
    if (!content || content.length > 20_000) throw new Error("Conteúdo deve ter entre 1 e 20000 caracteres.");
    if (input.scope === "workspace_shared" && !policy.permissions.includes("memory:write:shared")) {
      throw new Error("Permissão memory:write:shared necessária.");
    }
    const evidenceIds = [...new Set(input.evidenceIds ?? [])];
    for (const evidenceId of evidenceIds) {
      if (!(await this.repositories.evidence.getById(actor.workspaceId, evidenceId))) {
        throw new Error("Evidência inexistente neste workspace.");
      }
    }
    const now = new Date().toISOString();
    const memory: MemoryRecord = {
      id: randomUUID(),
      workspaceId: actor.workspaceId,
      ...(input.scope === "agent_private" ? { ownerAgentId: agent.id } : {}),
      kind: input.kind,
      scope: input.scope,
      status: input.scope === "agent_private" ? "accepted" : "candidate",
      content,
      contentType: input.contentType ?? "text",
      evidenceIds,
      tags: [...new Set((input.tags ?? []).map((tag) => String(tag).trim().toLowerCase()).filter(Boolean))].slice(0, 30),
      metadata: input.metadata ?? {},
      createdAt: now,
      updatedAt: now,
    };
    const created = await this.repositories.memories.create(memory);
    await this.learningEvent("agent", agent.id, actor.workspaceId, created.id, "memory.created", evidenceIds, `${created.scope}:${created.kind}`);
    await this.audit("agent", agent.id, actor.workspaceId, "memory.remember", "memory", created.id, { scope: created.scope, kind: created.kind, status: created.status });
    return created;
  }

  async recall(actor: PlatformActor, input: RecallInput = {}): Promise<RecalledMemory[]> {
    const { agent, policy } = await this.actor(actor);
    const scopes = input.scopes ?? ["agent_private", "workspace_shared"];
    if (scopes.includes("agent_private") && !policy.permissions.includes("memory:read:private")) {
      throw new Error("Permissão memory:read:private necessária.");
    }
    if (scopes.includes("workspace_shared") && !canAccessSharedMemory(policy)) {
      throw new Error("Permissão memory:read:shared necessária.");
    }
    const statuses: MemoryRecord["status"][] = input.includeCandidates
      ? ["accepted", "candidate"] : ["accepted"];
    const limit = Math.min(100, Math.max(1, input.limit ?? 20));
    const found = await this.repositories.memories.search({
      workspaceId: actor.workspaceId,
      requestingAgentId: agent.id,
      scopes,
      statuses,
      kinds: input.kinds,
      tags: input.tags,
      text: input.text?.trim().slice(0, 200),
      limit,
      before: input.before,
    });
    const visible = found.filter((memory) =>
      memory.workspaceId === actor.workspaceId &&
      (memory.scope === "workspace_shared" ||
        (memory.scope === "agent_private" && memory.ownerAgentId === agent.id && canAccessPrivateMemory(policy, agent.id)))
    );
    const queryTags = new Set((input.tags ?? []).map((tag) => tag.trim().toLowerCase()).filter(Boolean));
    const queryText = input.text?.trim().toLowerCase() ?? "";
    const scored: RecalledMemory[] = visible.map((memory) => {
      const tagHits = memory.tags.filter((tag) => queryTags.has(tag)).length;
      const textHit = queryText && memory.content.toLowerCase().includes(queryText) ? 1 : 0;
      return { ...memory, matchScore: textHit * 2 + tagHits };
    }).filter((memory) => queryTags.size === 0 || memory.matchScore! > 0 || !input.text);

    const seen = new Set(scored.map((memory) => memory.id));
    const expanded: RecalledMemory[] = [];
    for (const memory of scored) {
      const relations = await this.repositories.memories.listRelations(actor.workspaceId, memory.id);
      for (const relation of relations) {
        if (expanded.length + scored.length >= limit * 2) break;
        const otherId = relation.sourceMemoryId === memory.id ? relation.targetMemoryId : relation.sourceMemoryId;
        if (seen.has(otherId)) continue;
        const other = await this.repositories.memories.getById(actor.workspaceId, otherId);
        if (!other || other.status !== "accepted" || !this.canSee(other, agent, policy.permissions)) continue;
        seen.add(other.id);
        expanded.push({ ...other, matchScore: (memory.matchScore ?? 0) - 0.5, viaRelation: relation.relationType });
      }
    }
    return [...scored, ...expanded]
      .sort((a, b) => (b.matchScore ?? 0) - (a.matchScore ?? 0) || b.createdAt.localeCompare(a.createdAt))
      .slice(0, Math.min(100, limit * 2));
  }

  async relate(actor: PlatformActor, input: RelateInput): Promise<MemoryRelation> {
    const { agent, policy } = await this.actor(actor);
    if (!policy.permissions.includes("memory:relate")) throw new Error("Permissão memory:relate necessária.");
    const source = await this.repositories.memories.getById(actor.workspaceId, input.sourceMemoryId);
    const target = await this.repositories.memories.getById(actor.workspaceId, input.targetMemoryId);
    if (!source || !target) throw new Error("As duas memórias precisam existir no mesmo workspace.");
    if (!this.canSee(source, agent, policy.permissions) || !this.canSee(target, agent, policy.permissions)) {
      throw new Error("Sem acesso a uma das memórias.");
    }
    const evidenceIds = [...new Set(input.evidenceIds ?? [])];
    for (const evidenceId of evidenceIds) {
      if (!(await this.repositories.evidence.getById(actor.workspaceId, evidenceId))) {
        throw new Error("Evidência inexistente neste workspace.");
      }
    }
    const relation = await this.repositories.memories.createRelation({
      id: randomUUID(), workspaceId: actor.workspaceId,
      sourceMemoryId: source.id, targetMemoryId: target.id,
      relationType: input.relationType.trim().slice(0, 80),
      evidenceIds, createdByAgentId: agent.id, createdAt: new Date().toISOString(),
    });
    await this.learningEvent("agent", agent.id, actor.workspaceId, source.id, "relation.created", evidenceIds, relation.relationType);
    await this.audit("agent", agent.id, actor.workspaceId, "memory.relate", "memory_relation", relation.id, { sourceMemoryId: source.id, targetMemoryId: target.id, relationType: relation.relationType });
    return relation;
  }

  async listRelations(actor: PlatformActor, memoryId: MemoryId): Promise<MemoryRelation[]> {
    const { agent, policy } = await this.actor(actor);
    const memory = await this.repositories.memories.getById(actor.workspaceId, memoryId);
    if (!memory || !this.canSee(memory, agent, policy.permissions)) throw new Error("Memória não encontrada neste workspace.");
    return this.repositories.memories.listRelations(actor.workspaceId, memoryId);
  }

  async evaluate(actor: PlatformActor, memoryId: MemoryId, input: ReviewInput): Promise<MemoryRecord> {
    const { agent, policy } = await this.actor(actor);
    const memory = await this.repositories.memories.getById(actor.workspaceId, memoryId);
    if (!memory) throw new Error("Memória não encontrada neste workspace.");

    if (memory.scope === "workspace_shared") {
      if (!policy.permissions.includes("memory:review")) throw new Error("Permissão memory:review necessária.");
      if (memory.status !== "candidate") throw new Error("Somente memórias candidatas podem ser revisadas.");
      if (input.status === "accepted") {
        const evidence = await this.repositories.evidence.listByIds(actor.workspaceId, memory.evidenceIds);
        const hasIndependentEvidence = evidence.some((item) => INDEPENDENT_EVIDENCE_SOURCES.has(item.sourceType));
        if (!hasIndependentEvidence) {
          throw new Error("Memória compartilhada precisa de evidência independente para ser aceita.");
        }
      }
    } else {
      const isOwner = memory.ownerAgentId === agent.id;
      if (!isOwner || !policy.permissions.includes("memory:write")) {
        throw new Error("Somente o agente dono pode revisar memória privada.");
      }
      if (memory.status !== "candidate" && memory.status !== "accepted" && memory.status !== "rejected") {
        throw new Error("Status de memória privada inválido para revisão.");
      }
    }

    memory.status = input.status;
    memory.updatedAt = new Date().toISOString();
    await this.repositories.memories.update(memory);
    await this.learningEvent("agent", agent.id, actor.workspaceId, memory.id, input.status === "accepted" ? "memory.accepted" : "memory.rejected", memory.evidenceIds);
    await this.audit("agent", agent.id, actor.workspaceId, "memory.review", "memory", memory.id, { status: memory.status, scope: memory.scope });
    return memory;
  }

  async deleteMemory(actor: PlatformActor, memoryId: MemoryId): Promise<void> {
    const { agent, policy } = await this.actor(actor);
    const memory = await this.repositories.memories.getById(actor.workspaceId, memoryId);
    if (!memory || !this.canSee(memory, agent, policy.permissions)) {
      throw new Error("Memória não encontrada neste workspace.");
    }
    if (memory.scope === "workspace_shared") {
      if (!policy.permissions.includes("memory:review")) {
        throw new Error("Permissão memory:review necessária para apagar memória compartilhada.");
      }
    } else if (memory.ownerAgentId !== agent.id || !policy.permissions.includes("memory:write")) {
      throw new Error("Somente o agente dono pode apagar memória privada.");
    }
    await this.repositories.memories.delete(actor.workspaceId, memory.id);
    await this.audit("agent", agent.id, actor.workspaceId, "memory.delete", "memory", memory.id, {
      scope: memory.scope, kind: memory.kind, status: memory.status,
    });
  }

  async recordEvidence(actor: PlatformActor, input: RecordEvidenceInput): Promise<Evidence> {
    const { agent, policy } = await this.actor(actor);
    if (!policy.permissions.includes("memory:write")) throw new Error("Permissão memory:write necessária.");
    if (!EVIDENCE_SOURCE_TYPES.has(input.sourceType)) throw new Error("sourceType de evidência inválido.");
    const sourceId = input.sourceId.trim().slice(0, 500);
    if (!sourceId) throw new Error("sourceId é obrigatório.");
    const now = new Date().toISOString();
    const evidence: Evidence = {
      id: randomUUID(),
      workspaceId: actor.workspaceId,
      sourceType: input.sourceType,
      sourceId,
      submittedByAgentId: agent.id,
      ...(input.excerpt ? { excerpt: input.excerpt.trim().slice(0, 2000) } : {}),
      ...(input.sourceUri ? { sourceUri: input.sourceUri.trim().slice(0, 1000) } : {}),
      observedAt: input.observedAt?.trim() || now,
      recordedAt: now,
      ...(input.reliability === undefined ? {} : { reliability: Math.max(0, Math.min(1, input.reliability)) }),
      metadata: input.metadata ?? {},
    };
    const created = await this.repositories.evidence.create(evidence);
    await this.audit("agent", agent.id, actor.workspaceId, "evidence.create", "evidence", created.id, { sourceType: created.sourceType, sourceId: created.sourceId });
    return created;
  }

  async attachEvidence(actor: PlatformActor, memoryId: MemoryId, evidenceId: EvidenceId): Promise<MemoryRecord> {
    const { agent, policy } = await this.actor(actor);
    const memory = await this.repositories.memories.getById(actor.workspaceId, memoryId);
    if (!memory || !this.canSee(memory, agent, policy.permissions)) throw new Error("Memória não encontrada neste workspace.");
    if (!policy.permissions.includes("memory:write") && !(memory.scope === "agent_private" && memory.ownerAgentId === agent.id)) {
      throw new Error("Permissão memory:write necessária.");
    }
    const evidence = await this.repositories.evidence.getById(actor.workspaceId, evidenceId);
    if (!evidence) throw new Error("Evidência inexistente neste workspace.");
    if (!memory.evidenceIds.includes(evidenceId)) {
      memory.evidenceIds = [...memory.evidenceIds, evidenceId];
      memory.updatedAt = new Date().toISOString();
      await this.repositories.memories.update(memory);
      await this.learningEvent("agent", agent.id, actor.workspaceId, memory.id, "memory.evidence_attached", [evidenceId]);
      await this.audit("agent", agent.id, actor.workspaceId, "memory.attach_evidence", "memory", memory.id, { evidenceId });
    }
    return memory;
  }

  async memoryEvents(actor: PlatformActor, memoryId: MemoryId): Promise<LearningEvent[]> {
    const { agent, policy } = await this.actor(actor);
    const memory = await this.repositories.memories.getById(actor.workspaceId, memoryId);
    if (!memory || !this.canSee(memory, agent, policy.permissions)) throw new Error("Memória não encontrada neste workspace.");
    return this.repositories.learning.listByMemory(actor.workspaceId, memoryId);
  }

  async auditEvents(actor: PlatformActor, limit = 100): Promise<AuditEvent[]> {
    const { membership } = await this.actor(actor);
    if (membership.role !== "owner" && membership.role !== "admin") throw new Error("Somente owner/admin pode listar auditoria.");
    return this.repositories.audit.list(actor.workspaceId, limit);
  }

  async issueAgentCredential(actor: PlatformActor, agentId: AgentId): Promise<IssuedAgentCredential> {
    const { membership } = await this.actor(actor);
    if (membership.role !== "owner" && membership.role !== "admin") throw new Error("Somente owner/admin pode emitir credenciais.");
    const target = await this.repositories.agents.getById(actor.workspaceId, agentId);
    if (!target || target.status !== "active") throw new Error("Agente inexistente ou inativo neste workspace.");
    const token = randomBytes(32).toString("base64url");
    const credential = await this.repositories.credentials.create({
      id: randomUUID(), workspaceId: actor.workspaceId, agentId,
      tokenPrefix: token.slice(0, 8), tokenHash: hashToken(token), createdAt: new Date().toISOString(),
    });
    await this.audit("agent", actor.agentId, actor.workspaceId, "credential.issue", "agent", agentId, { credentialId: credential.id });
    return { credential: publicCredential(credential), token };
  }

  /** Operator/admin route helper: issues a credential without an agent actor. API guards authorization. */
  async issueWorkspaceAgentCredential(workspaceId: WorkspaceId, agentId: AgentId): Promise<IssuedAgentCredential> {
    const target = await this.repositories.agents.getById(workspaceId, agentId);
    if (!target || target.status !== "active") throw new Error("Agente inexistente ou inativo neste workspace.");
    const token = randomBytes(32).toString("base64url");
    const credential = await this.repositories.credentials.create({
      id: randomUUID(), workspaceId, agentId,
      tokenPrefix: token.slice(0, 8), tokenHash: hashToken(token), createdAt: new Date().toISOString(),
    });
    await this.audit("operator", "operator", workspaceId, "credential.issue", "agent", agentId, { credentialId: credential.id });
    return { credential: publicCredential(credential), token };
  }

  async authenticateAgentToken(token: string): Promise<{ agent: Agent; credential: AgentCredential } | null> {
    const found = await this.repositories.credentials.findByTokenHash(hashToken(token));
    if (!found) return null;
    const workspace = await this.repositories.workspaces.getById(found.agent.workspaceId);
    if (!workspace || workspace.status !== "active" || found.agent.status !== "active") return null;
    await this.repositories.credentials.touchLastUsed(found.agent.workspaceId, found.agent.id);
    return { agent: found.agent, credential: publicCredential(found.credential) };
  }
}

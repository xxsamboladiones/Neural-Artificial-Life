import type { AgentId, EvidenceId, MemoryId, WorkspaceId } from "./ids.js";
export type MemoryKind = "semantic" | "episodic" | "procedural" | "associative";
export type MemoryScope = "agent_private" | "workspace_shared";
export type MemoryStatus = "candidate" | "accepted" | "rejected" | "archived";
export interface MemoryRecord { id: MemoryId; workspaceId: WorkspaceId; /** Required for private memories; omitted for shared memories. */ ownerAgentId?: AgentId; kind: MemoryKind; scope: MemoryScope; status: MemoryStatus; content: string; contentType: "text" | "json"; evidenceIds: EvidenceId[]; tags: string[]; metadata: Record<string, string | number | boolean>; createdAt: string; updatedAt: string; expiresAt?: string; }
export interface MemoryRelation { id: string; workspaceId: WorkspaceId; sourceMemoryId: MemoryId; relationType: string; targetMemoryId: MemoryId; evidenceIds: EvidenceId[]; createdByAgentId?: AgentId; createdAt: string; }
export interface CreateMemoryInput { id: MemoryId; workspaceId: WorkspaceId; agentId: AgentId; kind: MemoryKind; scope: MemoryScope; content: string; contentType?: "text" | "json"; evidenceIds?: EvidenceId[]; tags?: string[]; metadata?: Record<string, string | number | boolean>; createdAt: string; expiresAt?: string; }

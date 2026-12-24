import type { AgentId, MemoryId, WorkspaceId } from "../domain/ids.js";
import type { MemoryRecord, MemoryRelation } from "../domain/memory.js";
export interface MemoryQuery { workspaceId: WorkspaceId; requestingAgentId: AgentId; kinds?: MemoryRecord["kind"][]; statuses?: MemoryRecord["status"][]; scopes?: MemoryRecord["scope"][]; tags?: string[]; text?: string; limit?: number; before?: string; }
/** Every implementation must enforce workspace boundaries in every query. */
export interface MemoryRepository { create(memory: MemoryRecord): Promise<MemoryRecord>; getById(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<MemoryRecord | null>; search(query: MemoryQuery): Promise<MemoryRecord[]>; update(memory: MemoryRecord): Promise<void>; delete(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<void>; createRelation(relation: MemoryRelation): Promise<MemoryRelation>; listRelations(workspaceId: WorkspaceId, memoryId: MemoryId): Promise<MemoryRelation[]>; }

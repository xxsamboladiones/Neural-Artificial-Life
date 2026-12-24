import type { LearningEvent, MemoryEventType } from "../domain/events.js";
import type { MemoryId, WorkspaceId } from "../domain/ids.js";
export interface LearningEventRepository {
  record(event: Omit<LearningEvent, "id" | "createdAt"> & { id?: string; createdAt?: string }): Promise<LearningEvent>;
  listByMemory(workspaceId: WorkspaceId, memoryId: MemoryId, limit?: number): Promise<LearningEvent[]>;
  listByWorkspace(workspaceId: WorkspaceId, limit?: number): Promise<LearningEvent[]>;
}
export type { MemoryEventType };

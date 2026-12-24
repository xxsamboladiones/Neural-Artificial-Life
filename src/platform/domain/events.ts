import type { AgentId, AuditEventId, EvidenceId, LearningEventId, MemoryId, WorkspaceId } from "./ids.js";
export type PlatformActorType = "operator" | "agent" | "local";
export type MemoryEventType =
  | "memory.created"
  | "memory.accepted"
  | "memory.rejected"
  | "memory.archived"
  | "memory.evidence_attached"
  | "relation.created"
  | "evidence.created";
export interface AuditEvent {
  id: AuditEventId;
  workspaceId: WorkspaceId;
  actorType: PlatformActorType;
  actorId: string;
  action: string;
  targetType: string;
  targetId: string;
  payload: Record<string, string | number | boolean>;
  createdAt: string;
}
export interface LearningEvent {
  id: LearningEventId;
  workspaceId: WorkspaceId;
  memoryId: MemoryId;
  eventType: MemoryEventType;
  actorType: PlatformActorType;
  actorId: string;
  evidenceIds: EvidenceId[];
  reason?: string;
  createdAt: string;
}

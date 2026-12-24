/** Stable identifiers owned by the platform domain. */
export type WorkspaceId = string;
export type AgentId = string;
export type MemoryId = string;
export type EvidenceId = string;
export type LearningEventId = string;
export type AuditEventId = string;

export function assertNonEmptyId(value: string, field: string): void {
  if (!value.trim()) throw new Error(`${field} must not be empty.`);
}

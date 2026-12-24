import type { AuditEvent } from "../domain/events.js";
import type { WorkspaceId } from "../domain/ids.js";
export interface AuditEventRepository {
  record(event: AuditEvent): Promise<AuditEvent>;
  list(workspaceId: WorkspaceId, limit?: number): Promise<AuditEvent[]>;
}

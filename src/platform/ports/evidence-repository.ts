import type { Evidence } from "../domain/evidence.js";
import type { EvidenceId, WorkspaceId } from "../domain/ids.js";
export interface EvidenceRepository {
  create(evidence: Evidence): Promise<Evidence>;
  getById(workspaceId: WorkspaceId, evidenceId: EvidenceId): Promise<Evidence | null>;
  listByIds(workspaceId: WorkspaceId, evidenceIds: EvidenceId[]): Promise<Evidence[]>;
}

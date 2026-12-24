import type { AgentMembership } from "../domain/access.js";
import type { AgentId, WorkspaceId } from "../domain/ids.js";
export interface WorkspaceMembershipRepository {
  get(workspaceId: WorkspaceId, agentId: AgentId): Promise<AgentMembership | null>;
  upsert(membership: AgentMembership): Promise<AgentMembership>;
  listByWorkspace(workspaceId: WorkspaceId): Promise<AgentMembership[]>;
}

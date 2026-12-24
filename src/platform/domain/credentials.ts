import type { AgentId, WorkspaceId } from "./ids.js";
export interface AgentCredential {
  id: string;
  workspaceId: WorkspaceId;
  agentId: AgentId;
  tokenPrefix: string;
  createdAt: string;
  lastUsedAt?: string;
  revokedAt?: string;
}
export interface CreateAgentCredentialInput {
  id: string;
  workspaceId: WorkspaceId;
  agentId: AgentId;
  tokenPrefix: string;
  tokenHash: string;
  createdAt: string;
}

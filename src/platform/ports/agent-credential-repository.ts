import type { AgentCredential, CreateAgentCredentialInput } from "../domain/credentials.js";
import type { Agent } from "../domain/agent.js";
import type { AgentId, WorkspaceId } from "../domain/ids.js";
export interface AgentCredentialRecord extends AgentCredential { tokenHash: string; }
export interface AgentCredentialWithAgent { credential: AgentCredentialRecord; agent: Agent; }
export interface AgentCredentialRepository {
  create(input: CreateAgentCredentialInput): Promise<AgentCredentialRecord>;
  findByTokenHash(tokenHash: string): Promise<AgentCredentialWithAgent | null>;
  listByWorkspace(workspaceId: WorkspaceId): Promise<AgentCredentialRecord[]>;
  touchLastUsed(workspaceId: WorkspaceId, agentId: AgentId): Promise<void>;
  revoke(workspaceId: WorkspaceId, agentId: AgentId): Promise<void>;
}

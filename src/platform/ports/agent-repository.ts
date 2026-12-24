import type { Agent, RegisterAgentInput } from "../domain/agent.js";
import type { AgentId, WorkspaceId } from "../domain/ids.js";
export interface AgentRepository { register(input: RegisterAgentInput): Promise<Agent>; getById(workspaceId: WorkspaceId, agentId: AgentId): Promise<Agent | null>; listByWorkspace(workspaceId: WorkspaceId): Promise<Agent[]>; update(agent: Agent): Promise<void>; }

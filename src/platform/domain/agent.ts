import type { AgentId, WorkspaceId } from "./ids.js";
export type AgentStatus = "active" | "disabled" | "revoked";
export type AgentKind = "assistant" | "researcher" | "worker" | "orchestrator" | "custom";
export interface Agent { id: AgentId; workspaceId: WorkspaceId; name: string; kind: AgentKind; status: AgentStatus; /** Public metadata only; never store secrets here. */ metadata: Record<string, string | number | boolean>; createdAt: string; updatedAt: string; lastSeenAt?: string; }
export interface RegisterAgentInput { id: AgentId; workspaceId: WorkspaceId; name: string; kind?: AgentKind; metadata?: Record<string, string | number | boolean>; createdAt: string; }

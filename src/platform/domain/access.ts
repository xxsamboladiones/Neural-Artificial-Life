import type { AgentKind } from "./agent.js";
import type { AgentId, WorkspaceId } from "./ids.js";
export type WorkspaceRole = "owner" | "admin" | "developer" | "viewer";
export type MemoryPermission =
  | "memory:read:private"
  | "memory:read:shared"
  | "memory:write"
  | "memory:write:shared"
  | "memory:relate"
  | "memory:review";
export interface WorkspaceMembership { workspaceId: WorkspaceId; principalId: string; role: WorkspaceRole; createdAt: string; }
export interface AgentMembership { workspaceId: WorkspaceId; agentId: AgentId; role: WorkspaceRole; permissions: MemoryPermission[]; createdAt: string; updatedAt: string; }
export interface AgentAccessPolicy { workspaceId: WorkspaceId; agentId: AgentId; permissions: MemoryPermission[]; }
/** Authorization belongs at the service boundary, not in caller-provided payloads. */
export function canAccessPrivateMemory(policy: AgentAccessPolicy, ownerAgentId: AgentId): boolean {
  return policy.workspaceId.length > 0 && policy.agentId === ownerAgentId && policy.permissions.includes("memory:read:private");
}
export function canAccessSharedMemory(policy: AgentAccessPolicy): boolean {
  return policy.permissions.includes("memory:read:shared");
}
export function permissionsForRole(role: WorkspaceRole): MemoryPermission[] {
  if (role === "owner" || role === "admin") {
    return ["memory:read:private", "memory:read:shared", "memory:write", "memory:write:shared", "memory:relate", "memory:review"];
  }
  if (role === "developer") {
    return ["memory:read:private", "memory:read:shared", "memory:write", "memory:write:shared", "memory:relate"];
  }
  return ["memory:read:private", "memory:read:shared"];
}
export function membershipRoleForAgentKind(kind: AgentKind): WorkspaceRole {
  return kind === "orchestrator" ? "admin" : "developer";
}
export function permissionsForAgentKind(kind: AgentKind): MemoryPermission[] {
  return permissionsForRole(membershipRoleForAgentKind(kind));
}

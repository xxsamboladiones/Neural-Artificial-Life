import type { WorkspaceId } from "./ids.js";
export type WorkspaceStatus = "active" | "suspended" | "archived";
export type WorkspacePlan = "local" | "developer" | "business" | "enterprise";
export interface Workspace { id: WorkspaceId; name: string; slug: string; status: WorkspaceStatus; plan: WorkspacePlan; createdAt: string; updatedAt: string; }
export interface CreateWorkspaceInput { id: WorkspaceId; name: string; slug: string; plan?: WorkspacePlan; createdAt: string; }

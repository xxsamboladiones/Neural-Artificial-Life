import type { Workspace, CreateWorkspaceInput } from "../domain/workspace.js";
import type { WorkspaceId } from "../domain/ids.js";
export interface WorkspaceRepository { create(input: CreateWorkspaceInput): Promise<Workspace>; getById(id: WorkspaceId): Promise<Workspace | null>; getBySlug(slug: string): Promise<Workspace | null>; update(workspace: Workspace): Promise<void>; }

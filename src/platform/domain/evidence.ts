import type { EvidenceId, WorkspaceId } from "./ids.js";
export type EvidenceSourceType = "user" | "agent" | "agent_claim" | "tool" | "tool_result" | "document" | "external" | "model_output" | "imported";
/** Provenance records origin; it does not by itself prove truth. */
export interface Evidence { id: EvidenceId; workspaceId: WorkspaceId; sourceType: EvidenceSourceType; sourceId: string; submittedByAgentId?: import("./ids.js").AgentId; excerpt?: string; sourceUri?: string; observedAt: string; recordedAt: string; /** Not a calibrated truth probability. */ reliability?: number; metadata: Record<string, string | number | boolean>; }

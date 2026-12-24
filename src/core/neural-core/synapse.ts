import { randomUUID } from "node:crypto";
import { safeNumber } from "./activation.js";

export type EvidenceSource = "user" | "assistant" | "external" | "unverified";

export interface KnowledgeEvidenceEntry {
  relationType: string;
  confidence: number;
  sourceExperienceId: string;
  evidenceText: string;
  evidenceSource: EvidenceSource;
  timestamp: string;
}

export type SynapseOriginType = "explicit_relation" | "cooccurrence" | "manual" | "unknown";
export type SynapseChangeActor = "learning_engine" | "operator" | "system";

export interface SynapseChangeEntry {
  timestamp: string;
  weightBefore: number;
  weightAfter: number;
  delta: number;
  reason: string;
  relationType?: string;
  confidence?: number;
  sourceExperienceId?: string;
  evidenceText?: string;
  evidenceSource?: EvidenceSource;
  /** Proveniência operacional da alteração; não equivale a evidência factual. */
  originType?: SynapseOriginType;
  actor?: SynapseChangeActor;
}

export interface Synapse {
  id: string;
  source_id: string;
  target_id: string;
  weight: number;
  gradient: number;
  uses: number;
  changeHistory: SynapseChangeEntry[];
  /** Evidências factuais independentes da trilha curta de alterações de peso. */
  knowledgeEvidence?: KnowledgeEvidenceEntry[];
  created_at: string;
  updated_at: string;
}

export interface CreateSynapseOptions {
  id?: string;
  source_id: string;
  target_id: string;
  weight?: number;
  gradient?: number;
  uses?: number;
  changeHistory?: SynapseChangeEntry[];
  knowledgeEvidence?: KnowledgeEvidenceEntry[];
  created_at?: string;
  updated_at?: string;
}

const MAX_CHANGE_HISTORY = 30;

export type AssociativeConnectionStage = "candidate" | "strengthening" | "consolidated";

function normalizeAssociationEvidence(value: string): string {
  return value.slice(0, 200).trim().toLocaleLowerCase("pt-BR")
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/\s+/g, " ");
}

/** O estágio associativo nunca é usado como tipo de fato ou relação semântica. */
export function getAssociativeConnectionStage(synapse: Synapse): AssociativeConnectionStage {
  const evidence = new Set(
    synapse.changeHistory
      .filter((entry) => entry.reason.startsWith("association:") && entry.evidenceText)
      .map((entry) => normalizeAssociationEvidence(entry.evidenceText!))
      .filter(Boolean)
  );
  if (evidence.size >= 3) return "consolidated";
  if (evidence.size === 2) return "strengthening";
  return "candidate";
}

/**
 * Registra uma coativação como hipótese associativa, não como fato.
 * Repetições literais da mesma experiência não contam como evidência independente.
 */
export function reinforceAssociativeEvidence(
  synapse: Synapse,
  evidence: { experienceId: string; evidenceText: string }
): { updated: boolean; stage: AssociativeConnectionStage; evidenceCount: number } {
  const excerpt = evidence.evidenceText.slice(0, 200).trim();
  const normalized = normalizeAssociationEvidence(excerpt);
  const priorEvidence = new Set(
    synapse.changeHistory
      .filter((entry) => entry.reason.startsWith("association:") && entry.evidenceText)
      .map((entry) => normalizeAssociationEvidence(entry.evidenceText!))
      .filter(Boolean)
  );
  if (!normalized || priorEvidence.has(normalized)) {
    return {
      updated: false,
      stage: getAssociativeConnectionStage(synapse),
      evidenceCount: priorEvidence.size,
    };
  }

  const evidenceCount = priorEvidence.size + 1;
  const stage: AssociativeConnectionStage =
    evidenceCount >= 3 ? "consolidated" : evidenceCount === 2 ? "strengthening" : "candidate";
  const before = synapse.weight;
  const increment = 0.08 / Math.sqrt(evidenceCount);
  const after = Math.min(2, Math.max(0, before) + increment);
  recordSynapseChange(
    synapse,
    before,
    after,
    `association:${stage}`,
    MAX_CHANGE_HISTORY,
    {
      sourceExperienceId: evidence.experienceId,
      evidenceText: excerpt,
      originType: "cooccurrence",
      actor: "learning_engine",
    }
  );
  synapse.uses += 1;
  return { updated: true, stage, evidenceCount };
}

export function createSynapse(options: CreateSynapseOptions): Synapse {
  const now = new Date().toISOString();
  return {
    id: options.id ?? randomUUID(),
    source_id: options.source_id,
    target_id: options.target_id,
    weight: safeNumber(options.weight ?? 0.08, 0.08),
    gradient: safeNumber(options.gradient ?? 0, 0),
    uses: options.uses ?? 0,
    changeHistory: options.changeHistory ?? [],
    knowledgeEvidence: options.knowledgeEvidence ?? [],
    created_at: options.created_at ?? now,
    updated_at: options.updated_at ?? now,
  };
}

export function recordSynapseChange(
  synapse: Synapse,
  weightBefore: number,
  weightAfter: number,
  reason: string,
  maxHistory = MAX_CHANGE_HISTORY,
  evidence?: { relationType?: string; confidence?: number; sourceExperienceId?: string; evidenceText?: string; evidenceSource?: EvidenceSource; originType?: SynapseOriginType; actor?: SynapseChangeActor }
): void {
  const timestamp = new Date().toISOString();
  const safeBefore = safeNumber(weightBefore, 0);
  const safeAfter = safeNumber(weightAfter, 0);
  synapse.weight = safeAfter;
  synapse.updated_at = timestamp;
  synapse.changeHistory.unshift({
    timestamp,
    weightBefore: safeBefore,
    weightAfter: safeAfter,
    delta: safeAfter - safeBefore,
    reason,
    ...(evidence?.relationType ? { relationType: evidence.relationType.slice(0, 80) } : {}),
    ...(evidence?.confidence !== undefined ? { confidence: Math.max(0, Math.min(1, evidence.confidence)) } : {}),
    ...(evidence?.sourceExperienceId ? { sourceExperienceId: evidence.sourceExperienceId } : {}),
    ...(evidence?.evidenceText ? { evidenceText: evidence.evidenceText.slice(0, 200) } : {}),
    ...(evidence?.evidenceSource ? { evidenceSource: evidence.evidenceSource } : {}),
    ...(evidence?.originType ? { originType: evidence.originType } : {}),
    ...(evidence?.actor ? { actor: evidence.actor } : {}),
  });
  if (synapse.changeHistory.length > maxHistory) {
    const creation = synapse.changeHistory.find((entry) => entry.reason.startsWith("created:"));
    const recent = synapse.changeHistory.filter((entry) => entry !== creation).slice(0, Math.max(0, maxHistory - (creation ? 1 : 0)));
    synapse.changeHistory = creation ? [creation, ...recent] : recent;
  }
}

import { clamp, safeNumber } from "./activation.js";
import type { Neuron } from "./neuron.js";
import { recordSynapseChange, type Synapse } from "./synapse.js";

export interface HebbianOptions {
  learningRate?: number;
  maxWeightNorm?: number;
  maxSingleWeight?: number;
  recordHistory?: boolean;
  reason?: string;
}

/**
 * Aprendizado Hebbiano com normalização:
 *   Δwᵢⱼ = η_h × xᵢ × xⱼ
 * Normaliza a norma L2 das sinapses de entrada de cada neurônio de destino
 * para evitar crescimento ilimitado dos pesos.
 */
export function applyHebbianPlasticity(
  synapses: Synapse[],
  neuronById: Map<string, Neuron>,
  activeIds: Set<string>,
  options: HebbianOptions = {}
): number {
  const lr = safeNumber(options.learningRate ?? 0.08, 0.08);
  const maxWeightNorm = safeNumber(options.maxWeightNorm ?? 2.0, 2.0);
  const maxSingleWeight = safeNumber(options.maxSingleWeight ?? 1.5, 1.5);
  const recordHistory = options.recordHistory ?? true;
  const reason = options.reason ?? "hebbian";

  let updatedCount = 0;
  const touchedTargets = new Set<string>();

  for (const s of synapses) {
    if (!activeIds.has(s.source_id) || !activeIds.has(s.target_id)) continue;
    const src = neuronById.get(s.source_id);
    const dst = neuronById.get(s.target_id);
    if (!src || !dst) continue;

    const xi = safeNumber(src.activation, 0);
    const xj = safeNumber(dst.activation, 0);
    if (xi <= 0 || xj <= 0) continue;

    const delta = lr * xi * xj;
    if (Math.abs(delta) < 1e-9) continue;

    const before = safeNumber(s.weight, 0);
    const after = clamp(before + delta, -maxSingleWeight, maxSingleWeight);

    if (recordHistory) {
      recordSynapseChange(s, before, after, reason);
    } else {
      s.weight = after;
      s.updated_at = new Date().toISOString();
    }
    s.uses += 1;
    touchedTargets.add(s.target_id);
    updatedCount++;
  }

  // Normalização L2 por neurônio de destino para evitar saturação ilimitada
  if (maxWeightNorm > 0 && touchedTargets.size > 0) {
    const incomingByTarget = new Map<string, Synapse[]>();
    for (const s of synapses) {
      if (!touchedTargets.has(s.target_id)) continue;
      if (!incomingByTarget.has(s.target_id)) incomingByTarget.set(s.target_id, []);
      incomingByTarget.get(s.target_id)!.push(s);
    }

    for (const [, incoming] of incomingByTarget) {
      let normSq = 0;
      for (const s of incoming) {
        normSq += s.weight * s.weight;
      }
      const norm = Math.sqrt(normSq);
      if (norm > maxWeightNorm && norm > 0) {
        const scale = maxWeightNorm / norm;
        for (const s of incoming) {
          s.weight = safeNumber(s.weight * scale, 0);
        }
      }
    }
  }

  return updatedCount;
}

/**
 * Decaimento sináptico: conexões pouco utilizadas ou antigas perdem força gradualmente.
 */
export function applySynapticDecay(
  synapses: Synapse[],
  decayRate = 0.002,
  staleAgeMs = 0
): number {
  const factor = clamp(1 - safeNumber(decayRate, 0.002), 0.5, 1);
  const nowMs = Date.now();
  let decayed = 0;

  for (const s of synapses) {
    const ageMs = nowMs - Date.parse(s.updated_at);
    if (staleAgeMs > 0 && Number.isFinite(ageMs) && ageMs < staleAgeMs) {
      continue;
    }
    const next = safeNumber(s.weight * factor, 0);
    if (next !== s.weight) {
      s.weight = next;
      decayed++;
    }
  }

  return decayed;
}

/**
 * Remoção dinâmica de conexões muito fracas após avaliação.
 */
export function pruneWeakSynapses(
  synapses: Synapse[],
  threshold = 0.01
): { remaining: Synapse[]; removedCount: number } {
  const safeThreshold = Math.max(0, safeNumber(threshold, 0.01));
  const remaining = synapses.filter((s) => Math.abs(s.weight) >= safeThreshold);
  return {
    remaining,
    removedCount: synapses.length - remaining.length,
  };
}

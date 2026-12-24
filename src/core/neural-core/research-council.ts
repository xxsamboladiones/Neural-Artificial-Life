import type { Experience } from "./learning-engine.js";
import type { Neuron } from "./neuron.js";
import type { Synapse } from "./synapse.js";
import { evaluateMaskedRecovery } from "./associative-memory.js";

export interface NetworkAuditReport {
  generatedAt: string;
  neuronCount: number;
  synapseCount: number;
  directedDensity: number;
  isolatedNeuronIds: string[];
  weakSynapseIds: string[];
  danglingSynapseIds: string[];
  invalidParameterIds: string[];
  connectedComponents: number;
  averageAbsoluteWeight: number;
  findings: Array<{ code: string; severity: "info" | "warning" | "critical"; message: string; count: number }>;
}

export interface MaskedRecoveryCase {
  cueConcepts: string[];
  expectedConcept: string;
}

export interface RecoveryScore {
  tested: number;
  correct: number;
  recovered: number;
  incorrect: number;
  unknown: number;
  accuracy: number;
}

export interface SafePruningPreview {
  generatedAt: string;
  candidateSynapseIds: string[];
  baseline: RecoveryScore;
  afterPruning: RecoveryScore;
  accepted: boolean;
  reason: string;
  warning: string;
}

function cloneNeurons(neurons: Neuron[]): Neuron[] {
  return neurons.map((n) => ({
    ...n,
    activationHistory: [...n.activationHistory],
    learningHistory: [...n.learningHistory],
  }));
}

function cloneSynapses(synapses: Synapse[]): Synapse[] {
  return synapses.map((s) => ({
    ...s,
    changeHistory: [...s.changeHistory],
  }));
}

export function auditNetwork(
  neurons: Neuron[],
  synapses: Synapse[],
  options: { weakWeightThreshold?: number } = {}
): NetworkAuditReport {
  const weakThreshold = Math.max(0, options.weakWeightThreshold ?? 0.015);
  const neuronIds = new Set(neurons.map((n) => n.id));
  const degree = new Map<string, number>(neurons.map((n) => [n.id, 0]));
  const adjacency = new Map<string, Set<string>>(neurons.map((n) => [n.id, new Set<string>()]));
  const danglingSynapseIds: string[] = [];
  const invalidParameterIds: string[] = [];
  const weakSynapseIds: string[] = [];
  let absoluteWeightSum = 0;
  let validEdgeCount = 0;

  for (const n of neurons) {
    if (![n.bias, n.activation, n.importance].every(Number.isFinite)) {
      invalidParameterIds.push(n.id);
    }
  }

  for (const s of synapses) {
    if (!neuronIds.has(s.source_id) || !neuronIds.has(s.target_id)) {
      danglingSynapseIds.push(s.id);
      continue;
    }
    if (!Number.isFinite(s.weight) || !Number.isFinite(s.gradient)) {
      invalidParameterIds.push(s.id);
      continue;
    }
    validEdgeCount++;
    absoluteWeightSum += Math.abs(s.weight);
    degree.set(s.source_id, (degree.get(s.source_id) ?? 0) + 1);
    degree.set(s.target_id, (degree.get(s.target_id) ?? 0) + 1);
    adjacency.get(s.source_id)?.add(s.target_id);
    adjacency.get(s.target_id)?.add(s.source_id);
    if (Math.abs(s.weight) <= weakThreshold) weakSynapseIds.push(s.id);
  }

  const isolatedNeuronIds = neurons
    .filter((n) => (degree.get(n.id) ?? 0) === 0)
    .map((n) => n.id);

  let connectedComponents = 0;
  const visited = new Set<string>();
  for (const neuron of neurons) {
    if (visited.has(neuron.id)) continue;
    connectedComponents++;
    const queue = [neuron.id];
    visited.add(neuron.id);
    while (queue.length) {
      const current = queue.shift()!;
      for (const next of adjacency.get(current) ?? []) {
        if (!visited.has(next)) {
          visited.add(next);
          queue.push(next);
        }
      }
    }
  }

  const possibleEdges = neurons.length * Math.max(0, neurons.length - 1);
  const findings: NetworkAuditReport["findings"] = [];
  if (isolatedNeuronIds.length) findings.push({
    code: "isolated-neurons", severity: "info",
    message: "Há neurônios sem conexões; isolamento não significa inutilidade.",
    count: isolatedNeuronIds.length,
  });
  if (weakSynapseIds.length) findings.push({
    code: "weak-synapses", severity: "warning",
    message: "Existem sinapses com peso absoluto baixo; precisam de avaliação, não remoção automática.",
    count: weakSynapseIds.length,
  });
  if (danglingSynapseIds.length) findings.push({
    code: "dangling-synapses", severity: "critical",
    message: "Existem sinapses que apontam para neurônios inexistentes.",
    count: danglingSynapseIds.length,
  });
  if (invalidParameterIds.length) findings.push({
    code: "invalid-parameters", severity: "critical",
    message: "Foram encontrados pesos, bias, gradientes ou ativações não finitos.",
    count: invalidParameterIds.length,
  });

  return {
    generatedAt: new Date().toISOString(),
    neuronCount: neurons.length,
    synapseCount: synapses.length,
    directedDensity: possibleEdges ? validEdgeCount / possibleEdges : 0,
    isolatedNeuronIds,
    weakSynapseIds,
    danglingSynapseIds,
    invalidParameterIds: [...new Set(invalidParameterIds)],
    connectedComponents,
    averageAbsoluteWeight: validEdgeCount ? absoluteWeightSum / validEdgeCount : 0,
    findings,
  };
}

export function scoreMaskedRecovery(
  neurons: Neuron[],
  synapses: Synapse[],
  cases: MaskedRecoveryCase[]
): RecoveryScore {
  const score: RecoveryScore = {
    tested: 0, correct: 0, recovered: 0, incorrect: 0, unknown: 0, accuracy: 0,
  };
  for (const sample of cases) {
    if (!sample.expectedConcept || !sample.cueConcepts.length) continue;
    const result = evaluateMaskedRecovery(
      cloneNeurons(neurons),
      synapses,
      sample.cueConcepts,
      sample.expectedConcept
    );
    score.tested++;
    if (result.category === "correct_prediction") score.correct++;
    else if (result.category === "recovered_association") score.recovered++;
    else if (result.category === "incorrect_prediction") score.incorrect++;
    else score.unknown++;
  }
  score.accuracy = score.tested ? (score.correct + score.recovered) / score.tested : 0;
  return score;
}

/**
 * Produz uma simulação de poda em cópias isoladas. Nunca altera a rede recebida.
 * A poda só é recomendada quando há casos de teste e a recuperação não piora.
 */
export function previewSafePruning(
  neurons: Neuron[],
  synapses: Synapse[],
  cases: MaskedRecoveryCase[],
  options: { maxWeight?: number; maxUses?: number; protectImportance?: number } = {}
): SafePruningPreview {
  const maxWeight = Math.max(0, options.maxWeight ?? 0.01);
  const maxUses = Math.max(0, options.maxUses ?? 0);
  const protectImportance = options.protectImportance ?? 0.7;
  const neuronById = new Map(neurons.map((n) => [n.id, n]));
  const candidates = synapses.filter((s) => {
    const source = neuronById.get(s.source_id);
    const target = neuronById.get(s.target_id);
    if (!source || !target) return false;
    if (source.importance >= protectImportance || target.importance >= protectImportance) return false;
    return Math.abs(s.weight) <= maxWeight && s.uses <= maxUses;
  });
  const candidateIds = new Set(candidates.map((s) => s.id));
  const baseline = scoreMaskedRecovery(neurons, synapses, cases);
  const simulated = cloneSynapses(synapses).filter((s) => !candidateIds.has(s.id));
  const afterPruning = scoreMaskedRecovery(neurons, simulated, cases);
  const accepted = cases.length > 0 && candidates.length > 0 &&
    baseline.tested === afterPruning.tested &&
    afterPruning.accuracy >= baseline.accuracy;

  let reason = "Nenhuma alteração foi aprovada.";
  if (!cases.length) reason = "Forneça casos de teste independentes antes de avaliar a poda.";
  else if (!candidates.length) reason = "Não há sinapses elegíveis pelos limites de segurança.";
  else if (accepted) reason = "A simulação não reduziu a recuperação nos casos fornecidos; a poda pode ser considerada.";
  else reason = "A simulação reduziu a recuperação ou não produziu uma avaliação comparável.";

  return {
    generatedAt: new Date().toISOString(),
    candidateSynapseIds: [...candidateIds],
    baseline,
    afterPruning,
    accepted,
    reason,
    warning: "Prévia experimental: não altera nem persiste a rede. Use um conjunto de teste separado do treinamento.",
  };
}

/** Extrai casos leave-one-out de experiências para exploração, não para benchmark imparcial. */
export function deriveRecoveryCases(experiences: Experience[], limit = 100): MaskedRecoveryCase[] {
  const cases: MaskedRecoveryCase[] = [];
  for (const experience of experiences) {
    const concepts = [...new Set(experience.concepts)].filter(Boolean);
    if (concepts.length < 2) continue;
    for (let i = 0; i < concepts.length; i++) {
      cases.push({
        cueConcepts: concepts.filter((_, index) => index !== i),
        expectedConcept: concepts[i],
      });
      if (cases.length >= limit) return cases;
    }
  }
  return cases;
}

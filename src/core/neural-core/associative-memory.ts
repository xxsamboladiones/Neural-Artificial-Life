import { randomUUID } from "node:crypto";
import { findNeuronByLabel } from "./dynamic-growth.js";
import type { Neuron } from "./neuron.js";
import { spreadActivation } from "./propagation.js";
import type { Synapse } from "./synapse.js";

export type EvaluationCategory =
  | "correct_prediction"
  | "incorrect_prediction"
  | "recovered_association"
  | "unknown_association";

export interface EvaluationRecord {
  id: string;
  taskType: "masked_recovery" | "next_concept" | "relation_prediction";
  cueConcepts: string[];
  expectedConcept: string;
  predictedConcepts: string[];
  category: EvaluationCategory;
  confidence: number;
  timestamp: string;
  evaluationSource?: "in_sample" | "held_out";
}

export interface AssociativeMetrics {
  totalEvaluations: number;
  correctPredictions: number;
  recoveredAssociations: number;
  incorrectPredictions: number;
  unknownAssociations: number;
  recallRate: number;
}

/**
 * Avalia de forma auto-supervisionada se a rede consegue recuperar um conceito
 * ocultado (masked concept recovery) a partir dos demais conceitos presentes.
 *
 * Não trata a criação de conexão como prova de aprendizado: testa a recuperação
 * real através da propagação matemática de sinais na rede existente.
 */
export function evaluateMaskedRecovery(
  neurons: Neuron[],
  synapses: Synapse[],
  cueConcepts: string[],
  expectedConcept: string,
  evaluationSource: "in_sample" | "held_out" = "in_sample"
): EvaluationRecord {
  const timestamp = new Date().toISOString();
  const expectedNeuron = findNeuronByLabel(neurons, expectedConcept);
  const cueNeurons = cueConcepts
    .map((c) => findNeuronByLabel(neurons, c))
    .filter((n): n is Neuron => Boolean(n));

  if (!expectedNeuron || cueNeurons.length === 0) {
    return {
      id: randomUUID(),
      taskType: "masked_recovery",
      cueConcepts,
      expectedConcept,
      predictedConcepts: [],
      category: "unknown_association",
      confidence: 0,
      timestamp,
      evaluationSource,
    };
  }

  // Trabalha sobre cópias leves de ativação para não corromper o estado atual durante a avaliação
  const snapshot = neurons.map((n) => ({
    ...n,
    activationHistory: [...n.activationHistory],
    learningHistory: [...n.learningHistory],
  }));

  const { activated } = spreadActivation(
    snapshot,
    synapses,
    cueNeurons.map((n) => n.id),
    2
  );

  const cueIdSet = new Set(cueNeurons.map((n) => n.id));
  const nonCueActivated = activated.filter((n) => !cueIdSet.has(n.id));
  const predictedConcepts = nonCueActivated.slice(0, 5).map((n) => n.label);

  // Resolve the expected label through the same canonical matcher used for cue lookup.
  const matchIdx = nonCueActivated.findIndex((neuron) => neuron.id === expectedNeuron.id);

  let category: EvaluationCategory = "unknown_association";
  let confidence = 0;

  if (matchIdx >= 0) {
    confidence = nonCueActivated[matchIdx].activation;
    if (matchIdx < 3 && confidence >= 0.25) {
      category = "correct_prediction";
    } else if (confidence >= 0.1) {
      category = "recovered_association";
    } else {
      category = "incorrect_prediction";
    }
  } else if (nonCueActivated.length > 0) {
    category = "incorrect_prediction";
    confidence = 0;
  } else {
    category = "unknown_association";
    confidence = 0;
  }

  return {
    id: randomUUID(),
    taskType: "masked_recovery",
    cueConcepts,
    expectedConcept,
    predictedConcepts,
    category,
    confidence,
    timestamp,
    evaluationSource,
  };
}

/**
 * Prediz os próximos conceitos ou associações mais prováveis dado um conjunto de conceitos-guia.
 */
export function predictAssociatedConcepts(
  neurons: Neuron[],
  synapses: Synapse[],
  cueConcepts: string[],
  topK = 5,
  explicitRelationsOnly = false
): Array<{ label: string; activation: number; neuronId: string }> {
  const cueNeurons = cueConcepts
    .map((c) => findNeuronByLabel(neurons, c))
    .filter((n): n is Neuron => Boolean(n));
  if (cueNeurons.length === 0) return [];

  const cueIds = new Set(cueNeurons.map((n) => n.id));
  const snapshot = neurons.map((neuron) => ({
    ...neuron,
    activationHistory: [...(neuron.activationHistory ?? [])],
    learningHistory: [...(neuron.learningHistory ?? [])],
  }));
  const { activated } = spreadActivation(
    snapshot,
    synapses,
    [...cueIds],
    2,
    explicitRelationsOnly
  );

  return activated
    .filter((n) => !cueIds.has(n.id))
    .slice(0, topK)
    .map((n) => ({
      label: n.label,
      activation: n.activation,
      neuronId: n.id,
    }));
}

export function computeAssociativeMetrics(
  records: EvaluationRecord[]
): AssociativeMetrics {
  const total = records.length;
  let correctPredictions = 0;
  let recoveredAssociations = 0;
  let incorrectPredictions = 0;
  let unknownAssociations = 0;

  for (const r of records) {
    if (r.category === "correct_prediction") correctPredictions++;
    else if (r.category === "recovered_association") recoveredAssociations++;
    else if (r.category === "incorrect_prediction") incorrectPredictions++;
    else unknownAssociations++;
  }

  const hits = correctPredictions + recoveredAssociations;
  return {
    totalEvaluations: total,
    correctPredictions,
    recoveredAssociations,
    incorrectPredictions,
    unknownAssociations,
    recallRate: total > 0 ? hits / total : 0,
  };
}

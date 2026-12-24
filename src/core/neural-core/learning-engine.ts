import { randomUUID } from "node:crypto";
import {
  applyActivation,
  applyActivationDerivative,
  clamp,
  isTrainableActivation,
  safeNumber,
  type ActivationType,
} from "./activation.js";
import {
  computeAssociativeMetrics,
  evaluateMaskedRecovery,
  type AssociativeMetrics,
  type EvaluationRecord,
} from "./associative-memory.js";
import {
  ensureAssociativeSynapse,
  ensureConceptNeuron,
  isPlausibleConceptLabel,
  findNeuronByLabel,
  normalizeConceptLabel,
  pruneUnimportantIsolatedNeurons,
} from "./dynamic-growth.js";
import { applyHomeostasis } from "./homeostasis.js";
import { reinforceRelationWithEvidence } from "./cognitive-architecture.js";
import { computeLoss, computeLossGradient, type LossType } from "./loss.js";
import {
  createNeuron,
  recordNeuronLearning,
  type Neuron,
} from "./neuron.js";
import {
  DEFAULT_TRAINING_CONFIG,
  trainNetwork,
  type TrainingConfig,
  type TrainingResult,
  type TrainingSample,
} from "./optimizer.js";
import {
  applySynapticDecay,
  pruneWeakSynapses,
} from "./plasticity.js";
import {
  computeWeightedSum,
  spreadActivation,
  type PropagationSignal,
  type PropagationTrace,
} from "./propagation.js";
import { createSynapse, recordSynapseChange, reinforceAssociativeEvidence, type Synapse } from "./synapse.js";

export interface NetworkConfig {
  learningRate: number;
  hebbianRate: number;
  decayRate: number;
  maxNeurons: number;
  maxSynapses: number;
  gradientClip: number;
  targetActivity: number;
  defaultActivation: ActivationType;
  lossFn: LossType;
}

export const DEFAULT_NETWORK_CONFIG: NetworkConfig = {
  learningRate: 0.12,
  hebbianRate: 0.08,
  decayRate: 0.001,
  maxNeurons: 500,
  maxSynapses: 4000,
  gradientClip: 5.0,
  targetActivity: 0.25,
  defaultActivation: "sigmoid",
  lossFn: "mse",
};

export interface LossHistoryEntry {
  timestamp: string;
  loss: number;
  source: string;
  epoch?: number;
}

export interface Experience {
  id: string;
  input: string;
  concepts: string[];
  created_at: string;
}

export interface StoredTrainingExample {
  id: string;
  name: string;
  inputs: number[];
  targets: number[];
  created_at: string;
}

export interface BrainState {
  neurons: Neuron[];
  synapses: Synapse[];
  experiences: Experience[];
  lossHistory: LossHistoryEntry[];
  evaluations: EvaluationRecord[];
  trainingExamples: StoredTrainingExample[];
  config: NetworkConfig;
}

export interface ExperimentInput {
  inputs: number[];
  weights: number[];
  bias: number;
  activationFn: ActivationType;
  target?: number;
  learningRate?: number;
  lossFn?: LossType;
}

export interface ExperimentResult {
  weightedProducts: number[];
  weightedSum: number;
  bias: number;
  z: number;
  activation: number;
  derivative: number;
  trainable: boolean;
  loss?: number;
  dL_da?: number;
  delta?: number;
  weightGradients?: number[];
  biasGradient?: number;
  updatedWeights?: number[];
  updatedBias?: number;
}

/**
 * Executa um passo matemático completo no Laboratório de Experimentos.
 */
export function runExperimentStep(params: ExperimentInput): ExperimentResult {
  const inputs = params.inputs.map((v) => safeNumber(v, 0));
  const weights = params.weights.map((v) => safeNumber(v, 0));
  const bias = safeNumber(params.bias, 0);
  const fn = params.activationFn;

  const len = Math.min(inputs.length, weights.length);
  const weightedProducts: number[] = [];
  let weightedSum = 0;
  for (let i = 0; i < len; i++) {
    const prod = safeNumber(weights[i] * inputs[i], 0);
    weightedProducts.push(prod);
    weightedSum += prod;
  }
  weightedSum = safeNumber(weightedSum, 0);

  const z = computeWeightedSum(inputs, weights, bias);
  const activation = applyActivation(fn, z);
  const derivative = applyActivationDerivative(fn, z, activation);
  const trainable = isTrainableActivation(fn);

  const result: ExperimentResult = {
    weightedProducts,
    weightedSum,
    bias,
    z,
    activation,
    derivative,
    trainable,
  };

  if (params.target !== undefined) {
    const target = safeNumber(params.target, 0);
    const lossFn = params.lossFn ?? "mse";
    const lr = safeNumber(params.learningRate ?? 0.1, 0.1);

    const loss = computeLoss([activation], [target], lossFn);
    const dL_da = computeLossGradient([activation], [target], lossFn)[0];
    const delta = safeNumber(dL_da * derivative, 0);
    const weightGradients = inputs.map((x) => safeNumber(delta * x, 0));
    const biasGradient = delta;

    result.loss = loss;
    result.dL_da = dL_da;
    result.delta = delta;
    result.weightGradients = weightGradients;
    result.biasGradient = biasGradient;

    if (trainable) {
      result.updatedWeights = weights.map((w, i) =>
        safeNumber(w - lr * (weightGradients[i] ?? 0), w)
      );
      result.updatedBias = safeNumber(bias - lr * biasGradient, bias);
    } else {
      result.updatedWeights = [...weights];
      result.updatedBias = bias;
    }
  }

  return result;
}

/**
 * Constrói uma rede MLP (Multi-Layer Perceptron) para testes e experimentos supervisionados (ex.: XOR).
 */
export function buildFeedforwardNetwork(
  layerSizes: number[],
  activations: ActivationType[] = []
): {
  neurons: Neuron[];
  synapses: Synapse[];
  inputIds: string[];
  outputIds: string[];
} {
  const neurons: Neuron[] = [];
  const synapses: Synapse[] = [];
  const layers: Neuron[][] = [];

  for (let l = 0; l < layerSizes.length; l++) {
    const size = layerSizes[l];
    const layerNeurons: Neuron[] = [];
    const kind =
      l === 0 ? "input" : l === layerSizes.length - 1 ? "output" : "hidden";
    const fn =
      activations[l] ??
      (kind === "input" ? "linear" : "sigmoid");

    for (let i = 0; i < size; i++) {
      const n = createNeuron({
        label: `${kind}_${l}_${i}`,
        kind,
        layer: l,
        bias: kind === "input" ? 0 : (Math.random() - 0.5) * 0.5,
        activationFn: fn,
        importance: 1.0,
      });
      neurons.push(n);
      layerNeurons.push(n);
    }
    layers.push(layerNeurons);
  }

  for (let l = 0; l < layers.length - 1; l++) {
    const srcLayer = layers[l];
    const dstLayer = layers[l + 1];
    const scale = Math.sqrt(2 / (srcLayer.length + dstLayer.length));
    for (const src of srcLayer) {
      for (const dst of dstLayer) {
        synapses.push(
          createSynapse({
            source_id: src.id,
            target_id: dst.id,
            weight: (Math.random() * 2 - 1) * scale,
          })
        );
      }
    }
  }

  return {
    neurons,
    synapses,
    inputIds: layers[0].map((n) => n.id),
    outputIds: layers[layers.length - 1].map((n) => n.id),
  };
}

export class LearningEngine {
  state: BrainState;

  constructor(initialState: Partial<BrainState> = {}) {
    // Limpa artefatos semânticos antigos antes de reabrir uma rede persistida.
    // Neurônios estruturais são preservados; conceitos em forma de frase ou
    // com mistura acidental de alfabetos são descartados com suas sinapses.
    const neurons = (initialState.neurons ?? []).filter((neuron) =>
      neuron.kind !== "concept" || isPlausibleConceptLabel(neuron.label)
    );
    const neuronIds = new Set(neurons.map((neuron) => neuron.id));
    const synapses = (initialState.synapses ?? []).filter((synapse) =>
      neuronIds.has(synapse.source_id) && neuronIds.has(synapse.target_id)
    );

    this.state = {
      neurons,
      synapses,
      experiences: initialState.experiences ?? [],
      lossHistory: initialState.lossHistory ?? [],
      evaluations: initialState.evaluations ?? [],
      trainingExamples: initialState.trainingExamples ?? [],
      config: { ...DEFAULT_NETWORK_CONFIG, ...(initialState.config ?? {}) },
    };
  }

  /**
   * Processa uma experiência (mensagem + conceitos extraídos):
   * 1. Avalia recuperação associativa ANTES de reforçar conexões.
   * 2. Cria neurônios e sinapses dinamicamente (respeitando limites).
   * 3. Aplica plasticidade Hebbiana normalizada.
   * 4. Refina pesos locais por gradiente descendente auto-supervisionado.
   * 5. Aplica homeostase e decaimento sináptico conservador.
   */
  processExperience(
    input: string,
    concepts: string[],
    relations?: Array<{ source: string; relation: string; target: string; evidenceText?: string; evidenceSource?: "user" | "assistant" | "external" | "unverified" }>
  ): {
    experience: Experience;
    concepts: string[];
    evaluation?: EvaluationRecord;
    loss?: number;
    relationReport: {
      accepted: number;
      rejected: Array<{ source: string; relation: string; target: string; reason: string }>;
    };
    associativeGrowth: {
      createdNeurons: number;
      createdSynapses: number;
      reinforcedSynapses: number;
      newlyConsolidatedAssociations: number;
    };
  } {
    // Deduplicate semantic variants before evaluation and pair generation.
    // Keep the first surface form as the display label, but use a canonical key.
    const uniqueByCanonical = new Map<string, string>();
    for (const concept of concepts) {
      const clean = concept.trim().slice(0, 64);
      const canonical = normalizeConceptLabel(clean);
      if (clean.length > 1 && canonical && !uniqueByCanonical.has(canonical)) {
        uniqueByCanonical.set(canonical, clean);
      }
    }
    const unique = [...uniqueByCanonical.values()].slice(0, 12);

    let evaluation: EvaluationRecord | undefined;
    if (unique.length >= 2) {
      const cues = unique.slice(0, -1);
      const masked = unique[unique.length - 1];
      evaluation = evaluateMaskedRecovery(
        this.state.neurons,
        this.state.synapses,
        cues,
        masked
      );
      this.state.evaluations.unshift(evaluation);
      if (this.state.evaluations.length > 200) {
        this.state.evaluations.length = 200;
      }
    }

    const growthCfg = {
      maxNeurons: this.state.config.maxNeurons,
      maxSynapses: this.state.config.maxSynapses,
      initialWeight: 0.12,
      defaultActivation: this.state.config.defaultActivation,
    };

    const experienceId = randomUUID();
    const activeNeurons: Neuron[] = [];
    const pushActiveNeuron = (neuron: Neuron | null) => {
      if (neuron && !activeNeurons.some((item) => item.id === neuron.id)) {
        activeNeurons.push(neuron);
      }
    };
    let createdConceptNeurons = 0;
    for (const label of unique) {
      const { neuron, created } = ensureConceptNeuron(
        this.state.neurons,
        label,
        growthCfg
      );
      if (created) createdConceptNeurons += 1;
      pushActiveNeuron(neuron);
    }

    let associativeSynapsesCreated = 0;
    let associativeSynapsesReinforced = 0;
    let newlyConsolidatedAssociations = 0;
    const explicitPairs = new Set<string>();
    let acceptedRelations = 0;
    const rejectedRelations: Array<{ source: string; relation: string; target: string; reason: string }> = [];
    const rejectRelation = (relation: { source: string; relation: string; target: string }, reason: string) => {
      if (rejectedRelations.length < 12) {
        rejectedRelations.push({
          source: relation.source.slice(0, 64),
          relation: relation.relation.slice(0, 80),
          target: relation.target.slice(0, 64),
          reason,
        });
      }
    };

    // Relações semânticas explícitas continuam sendo registradas separadamente
    // com proveniência literal e são as únicas que entram no grafo de fatos.
    for (const relation of relations ?? []) {
      const evidenceText = relation.evidenceText?.trim().slice(0, 200) ?? "";
      const normalizedInput = ` ${normalizeConceptLabel(input)} `;
      const normalizedEvidence = ` ${normalizeConceptLabel(evidenceText)} `;
      const normalizedSource = normalizeConceptLabel(relation.source);
      const normalizedTarget = normalizeConceptLabel(relation.target);

      let rejectReason: string | null = null;
      if (relation.evidenceSource !== "user" || !evidenceText) {
        rejectReason = "missing_user_evidence";
      } else if (normalizedSource.length <= 1 || normalizedTarget.length <= 1 || normalizedSource === normalizedTarget) {
        rejectReason = "invalid_endpoints";
      } else if (!(
        input.includes(evidenceText) &&
        normalizedEvidence.includes(` ${normalizedSource} `) &&
        normalizedEvidence.includes(` ${normalizedTarget} `) &&
        normalizedInput.includes(normalizedEvidence.trim())
      )) {
        rejectReason = "evidence_not_literal";
      }
      if (rejectReason) {
        rejectRelation(relation, rejectReason);
        continue;
      }

      const sourceResult = ensureConceptNeuron(this.state.neurons, relation.source, growthCfg);
      const targetResult = ensureConceptNeuron(this.state.neurons, relation.target, growthCfg);
      const source = sourceResult.neuron;
      const target = targetResult.neuron;
      if (!source || !target) {
        rejectRelation(relation, "neuron_capacity_reached");
        continue;
      }
      if (source.id === target.id) {
        rejectRelation(relation, "self_relation");
        continue;
      }

      pushActiveNeuron(source);
      pushActiveNeuron(target);
      explicitPairs.add([source.id, target.id].sort().join("::"));
      const result = ensureAssociativeSynapse(this.state.synapses, source, target, growthCfg);
      if (result.synapse) {
        if (result.created) {
          recordSynapseChange(result.synapse, result.synapse.weight, result.synapse.weight, "created:explicit_relation", 30, {
            relationType: relation.relation,
            sourceExperienceId: experienceId,
            evidenceText,
            evidenceSource: "user",
            originType: "explicit_relation",
            actor: "learning_engine",
          });
        }
        reinforceRelationWithEvidence(result.synapse, {
          relation: relation.relation,
          experienceId,
          evidenceText,
          evidenceSource: "user",
        });
        acceptedRelations += 1;
      }
    }

    // Crescimento associativo: conceitos presentes na mesma experiência podem
    // formar caminhos candidatos bidirecionais, sem receber relationType.
    // Um par explicitamente tipado nesta experiência não precisa de candidato paralelo.
    const maxPairsPerExperience = 4;
    let consideredPairs = 0;
    for (let i = 0; i < activeNeurons.length && consideredPairs < maxPairsPerExperience; i++) {
      for (let j = i + 1; j < activeNeurons.length && consideredPairs < maxPairsPerExperience; j++) {
        const source = activeNeurons[i];
        const target = activeNeurons[j];
        if (explicitPairs.has([source.id, target.id].sort().join("::"))) continue;
        consideredPairs++;

        for (const [from, to] of [[source, target], [target, source]] as const) {
          const result = ensureAssociativeSynapse(this.state.synapses, from, to, {
            ...growthCfg,
            initialWeight: 0.04,
          });
          if (!result.synapse) continue;
          if (result.created) {
            associativeSynapsesCreated++;
            recordSynapseChange(result.synapse, result.synapse.weight, result.synapse.weight, "created:cooccurrence", 30, {
              sourceExperienceId: experienceId,
              evidenceText: input,
              originType: "cooccurrence",
              actor: "learning_engine",
            });
          }

          const reinforced = reinforceAssociativeEvidence(result.synapse, {
            experienceId,
            evidenceText: input,
          });
          if (reinforced.updated) associativeSynapsesReinforced++;
          if (reinforced.updated && reinforced.evidenceCount === 3) {
            newlyConsolidatedAssociations++;
          }
        }
      }
    }

    // Associações por coocorrência permanecem candidatas; relações factuais
    // só entram pelo caminho de evidência de usuário validada acima.
    const avgLoss: number | undefined = undefined;


    // A ativação 1.0 registrada acima representa presença do conceito na experiência,
    // não uma resposta calculada pela função de ativação. Ela não deve dirigir ajustes
    // homeostáticos de bias; nesta etapa a homeostase apenas limita pesos.
    applyHomeostasis(this.state.neurons, this.state.synapses, {
      targetActivity: this.state.config.targetActivity,
      adjustBias: false,
    });
    applySynapticDecay(
      this.state.synapses,
      this.state.config.decayRate,
      7 * 24 * 60 * 60 * 1000
    );

    const experience: Experience = {
      id: experienceId,
      input,
      concepts: unique,
      created_at: new Date().toISOString(),
    };
    this.state.experiences.unshift(experience);
    if (this.state.experiences.length > 500) {
      this.state.experiences.length = 500;
    }

    return {
      experience,
      concepts: unique,
      evaluation,
      loss: avgLoss,
      relationReport: {
        accepted: acceptedRelations,
        rejected: rejectedRelations,
      },
      associativeGrowth: {
        createdNeurons: createdConceptNeurons,
        createdSynapses: associativeSynapsesCreated,
        reinforcedSynapses: associativeSynapsesReinforced,
        newlyConsolidatedAssociations,
      },
    };
  }

  /**
   * Propaga ativação na rede associativa a partir de rótulos iniciais.
   * A propagação roda em snapshot para não gravar históricos/pesos; depois apenas
   * os campos transitórios de ativação (z, activation, last_active) são copiados
   * de volta para a rede viva, servindo como "última ativação conhecida".
   */
  activateByLabels(
    seedLabels: string[],
    depth = 2,
    explicitRelationsOnly = false
  ): { activated: Neuron[]; signals: PropagationSignal[]; traces: PropagationTrace[] } {
    const seedIds = seedLabels
      .map((l) => findNeuronByLabel(this.state.neurons, l)?.id)
      .filter((id): id is string => Boolean(id));

    const snapshot = this.state.neurons.map((neuron) => ({
      ...neuron,
      activationHistory: [...(neuron.activationHistory ?? [])],
      learningHistory: [...(neuron.learningHistory ?? [])],
    }));
    const result = spreadActivation(snapshot, this.state.synapses, seedIds, depth, explicitRelationsOnly);

    const transientById = new Map(snapshot.map((neuron) => [neuron.id, neuron]));
    for (const live of this.state.neurons) {
      const propagated = transientById.get(live.id);
      if (!propagated) continue;
      live.z = propagated.z;
      live.activation = propagated.activation;
      live.last_active = propagated.last_active;
    }

    return result;
  }

  /**
   * Treinamento supervisionado genérico sobre um subgrafo ou rede MLP.
   */
  trainSupervisedSubgraph(
    neurons: Neuron[],
    synapses: Synapse[],
    inputIds: string[],
    outputIds: string[],
    dataset: TrainingSample[],
    config: Partial<TrainingConfig> = {}
  ): TrainingResult {
    const result = trainNetwork(
      neurons,
      synapses,
      inputIds,
      outputIds,
      dataset,
      {
        ...DEFAULT_TRAINING_CONFIG,
        learningRate: this.state.config.learningRate,
        lossFn: this.state.config.lossFn,
        gradientClip: this.state.config.gradientClip,
        ...config,
      }
    );

    for (const entry of result.history) {
      this.state.lossHistory.unshift({
        timestamp: new Date().toISOString(),
        loss: entry.loss,
        source: "supervised",
        epoch: entry.epoch,
      });
    }
    if (this.state.lossHistory.length > 300) {
      this.state.lossHistory.length = 300;
    }

    return result;
  }

  applyDecayAndPrune(decayRate = 0.002, pruneThreshold = 0.005): {
    removedSynapses: number;
    removedNeurons: number;
  } {
    applySynapticDecay(this.state.synapses, decayRate, 0);
    const { remaining: remSyn, removedCount: removedSynapses } =
      pruneWeakSynapses(this.state.synapses, pruneThreshold);
    this.state.synapses = remSyn;

    const { remaining: remNeurons, removedCount: removedNeurons } =
      pruneUnimportantIsolatedNeurons(this.state.neurons, this.state.synapses);
    this.state.neurons = remNeurons;

    return { removedSynapses, removedNeurons };
  }

  getAssociativeMetrics(): AssociativeMetrics {
    return computeAssociativeMetrics(this.state.evaluations);
  }
}

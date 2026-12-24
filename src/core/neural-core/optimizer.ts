import { clamp, safeNumber } from "./activation.js";
import { backpropagateSample } from "./backpropagation.js";
import type { LossType } from "./loss.js";
import { recordNeuronLearning, type Neuron } from "./neuron.js";
import { recordSynapseChange, type Synapse } from "./synapse.js";

export interface TrainingConfig {
  learningRate: number;
  epochs: number;
  batchSize: number;
  lossFn: LossType;
  stopLossThreshold: number;
  gradientClip: number;
  weightDecay?: number;
  shuffle?: boolean;
  recordHistory?: boolean;
}

export interface TrainingSample {
  inputs: number[];
  targets: number[];
}

export interface EpochMetrics {
  epoch: number;
  loss: number;
  maxGradient: number;
  clippedSteps: number;
}

export interface TrainingResult {
  epochsRun: number;
  converged: boolean;
  finalLoss: number;
  history: EpochMetrics[];
}

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  learningRate: 0.1,
  epochs: 500,
  batchSize: 1,
  lossFn: "mse",
  stopLossThreshold: 0.001,
  gradientClip: 5.0,
  weightDecay: 0,
  shuffle: true,
  recordHistory: false,
};

/**
 * Aplica atualização SGD nos pesos e biases acumulados em um mini-batch:
 *   wᵢ = wᵢ - η × ∂L/∂wᵢ
 *   b  = b  - η × ∂L/∂b
 */
export function applySGDUpdate(
  neurons: Neuron[],
  synapses: Synapse[],
  accumulatedSynapseGrads: Map<string, number>,
  accumulatedBiasGrads: Map<string, number>,
  batchCount: number,
  config: Pick<TrainingConfig, "learningRate" | "gradientClip" | "weightDecay" | "recordHistory">,
  reason = "sgd"
): void {
  const lr = safeNumber(config.learningRate, 0.1);
  const clip = safeNumber(config.gradientClip, 5.0);
  const weightDecay = safeNumber(config.weightDecay ?? 0, 0);
  const invBatch = batchCount > 0 ? 1 / batchCount : 1;

  for (const s of synapses) {
    const rawGrad = (accumulatedSynapseGrads.get(s.id) ?? 0) * invBatch;
    const grad =
      clip > 0 ? clamp(rawGrad, -clip, clip) : safeNumber(rawGrad, 0);
    const before = safeNumber(s.weight, 0);
    const decayTerm = weightDecay * before;
    const after = clamp(before - lr * (grad + decayTerm), -50, 50);

    if (config.recordHistory) {
      recordSynapseChange(s, before, after, reason);
    } else {
      s.weight = after;
      s.updated_at = new Date().toISOString();
    }
    s.uses += 1;
  }

  for (const n of neurons) {
    if (!accumulatedBiasGrads.has(n.id)) continue;
    const rawGrad = accumulatedBiasGrads.get(n.id)! * invBatch;
    const grad =
      clip > 0 ? clamp(rawGrad, -clip, clip) : safeNumber(rawGrad, 0);
    const before = safeNumber(n.bias, 0);
    const after = clamp(before - lr * grad, -50, 50);
    n.bias = after;

    if (config.recordHistory) {
      recordNeuronLearning(n, before, after, grad, reason);
    }
  }
}

/**
 * Executa treinamento supervisionado com SGD (mini-batch ou estocástico),
 * critério de parada por perda e proteção contra explosão de gradientes.
 */
export function trainNetwork(
  neurons: Neuron[],
  synapses: Synapse[],
  inputIds: string[],
  outputIds: string[],
  dataset: TrainingSample[],
  partialConfig: Partial<TrainingConfig> = {}
): TrainingResult {
  const config: TrainingConfig = { ...DEFAULT_TRAINING_CONFIG, ...partialConfig };
  if (dataset.length === 0) {
    return { epochsRun: 0, converged: false, finalLoss: 0, history: [] };
  }

  const batchSize = Math.max(1, Math.min(config.batchSize, dataset.length));
  const history: EpochMetrics[] = [];
  let converged = false;
  let finalLoss = Infinity;

  const indices = dataset.map((_, idx) => idx);

  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    if (config.shuffle) {
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }
    }

    let epochLossSum = 0;
    let epochMaxGrad = 0;
    let clippedSteps = 0;

    for (let start = 0; start < indices.length; start += batchSize) {
      const batchIndices = indices.slice(start, start + batchSize);
      const accSynGrads = new Map<string, number>();
      const accBiasGrads = new Map<string, number>();

      for (const sampleIdx of batchIndices) {
        const sample = dataset[sampleIdx];
        if (sample.inputs.length !== inputIds.length) {
          throw new Error("Tamanho da entrada incompatível com inputIds.");
        }

        const inputMap = new Map<string, number>();
        inputIds.forEach((id, k) => inputMap.set(id, sample.inputs[k]));

        const res = backpropagateSample(
          neurons,
          synapses,
          inputMap,
          outputIds,
          sample.targets,
          {
            lossFn: config.lossFn,
            gradientClip: config.gradientClip,
            recordHistory: false,
          }
        );

        epochLossSum += res.loss;
        if (res.maxGradientMagnitude > epochMaxGrad) {
          epochMaxGrad = res.maxGradientMagnitude;
        }
        if (res.clipped) clippedSteps += 1;

        for (const [synId, grad] of res.synapseGradients) {
          accSynGrads.set(synId, (accSynGrads.get(synId) ?? 0) + grad);
        }
        for (const [nId, grad] of res.biasGradients) {
          accBiasGrads.set(nId, (accBiasGrads.get(nId) ?? 0) + grad);
        }
      }

      applySGDUpdate(
        neurons,
        synapses,
        accSynGrads,
        accBiasGrads,
        batchIndices.length,
        config,
        `sgd:epoch:${epoch}`
      );
    }

    finalLoss = epochLossSum / dataset.length;
    history.push({
      epoch,
      loss: finalLoss,
      maxGradient: epochMaxGrad,
      clippedSteps,
    });

    if (finalLoss <= config.stopLossThreshold) {
      converged = true;
      break;
    }
  }

  return {
    epochsRun: history.length,
    converged,
    finalLoss,
    history,
  };
}

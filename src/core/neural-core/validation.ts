import { computeLoss, type LossType } from "./loss.js";
import type { Neuron } from "./neuron.js";
import type { TrainingSample } from "./optimizer.js";
import { forwardDAG } from "./propagation.js";
import type { Synapse } from "./synapse.js";

export interface GeneralizationReport {
  testSamples: number;
  averageLoss: number;
  accuracy: number;
  predictions: Array<{
    inputs: number[];
    targets: number[];
    outputs: number[];
  }>;
}

/**
 * Divide um conjunto de dados em treino e teste de forma determinística ou embaralhada,
 * garantindo que exemplos de teste não sejam usados no treinamento.
 */
export function trainTestSplit(
  dataset: TrainingSample[],
  testRatio = 0.25,
  shuffle = true
): { train: TrainingSample[]; test: TrainingSample[] } {
  const copy = [...dataset];
  if (shuffle) {
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
  }
  const testCount = Math.max(1, Math.round(copy.length * testRatio));
  return {
    test: copy.slice(0, testCount),
    train: copy.slice(testCount),
  };
}

/**
 * Avalia a generalização da rede em exemplos nunca vistos durante o treinamento.
 */
export function evaluateGeneralization(
  neurons: Neuron[],
  synapses: Synapse[],
  inputIds: string[],
  outputIds: string[],
  testDataset: TrainingSample[],
  lossFn: LossType = "mse",
  threshold = 0.5
): GeneralizationReport {
  if (testDataset.length === 0) {
    return { testSamples: 0, averageLoss: 0, accuracy: 0, predictions: [] };
  }

  let totalLoss = 0;
  let correct = 0;
  const predictions: GeneralizationReport["predictions"] = [];

  for (const sample of testDataset) {
    const inputMap = new Map<string, number>();
    inputIds.forEach((id, idx) => inputMap.set(id, sample.inputs[idx]));
    const { outputs } = forwardDAG(neurons, synapses, inputMap);
    const pred = outputIds.map((id) => outputs.get(id)?.activation ?? 0);

    totalLoss += computeLoss(pred, sample.targets, lossFn);
    const isCorrect = pred.every((p, idx) => {
      const pc = p >= threshold ? 1 : 0;
      const tc = sample.targets[idx] >= threshold ? 1 : 0;
      return pc === tc;
    });
    if (isCorrect) correct++;

    predictions.push({
      inputs: sample.inputs,
      targets: sample.targets,
      outputs: pred,
    });
  }

  return {
    testSamples: testDataset.length,
    averageLoss: totalLoss / testDataset.length,
    accuracy: correct / testDataset.length,
    predictions,
  };
}

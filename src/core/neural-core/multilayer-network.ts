import type { ActivationType } from "./activation.js";
import { computeLoss, type LossType } from "./loss.js";
import { createNeuron, type Neuron } from "./neuron.js";
import {
  trainNetwork,
  type TrainingConfig,
  type TrainingResult,
  type TrainingSample,
} from "./optimizer.js";
import { forwardDAG } from "./propagation.js";
import { createSynapse, type Synapse } from "./synapse.js";

/**
 * Rede neural multicamada (MLP / DAG configurável) com neurônios individuais,
 * sinapses independentes, propagação direta e treinamento por Backpropagation.
 */
export class MultilayerNetwork {
  readonly neurons: Neuron[];
  readonly synapses: Synapse[];
  readonly inputIds: string[];
  readonly outputIds: string[];
  readonly layerSizes: number[];

  constructor(layerSizes: number[], activations: ActivationType[] = []) {
    if (layerSizes.length < 2) {
      throw new Error("A rede multicamada requer ao menos 2 camadas (entrada e saída).");
    }
    this.layerSizes = [...layerSizes];
    this.neurons = [];
    this.synapses = [];
    const layers: Neuron[][] = [];

    for (let l = 0; l < layerSizes.length; l++) {
      const size = layerSizes[l];
      const layerNeurons: Neuron[] = [];
      const kind =
        l === 0 ? "input" : l === layerSizes.length - 1 ? "output" : "hidden";
      const fn = activations[l] ?? (kind === "input" ? "linear" : "sigmoid");

      for (let i = 0; i < size; i++) {
        const n = createNeuron({
          label: `${kind}_${l}_${i}`,
          kind,
          layer: l,
          bias: kind === "input" ? 0 : (Math.random() - 0.5) * 0.5,
          activationFn: fn,
          importance: 1.0,
        });
        this.neurons.push(n);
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
          this.synapses.push(
            createSynapse({
              source_id: src.id,
              target_id: dst.id,
              weight: (Math.random() * 2 - 1) * scale,
            })
          );
        }
      }
    }

    this.inputIds = layers[0].map((n) => n.id);
    this.outputIds = layers[layers.length - 1].map((n) => n.id);
  }

  forward(inputs: number[]): number[] {
    if (inputs.length !== this.inputIds.length) {
      throw new Error(
        `Esperado ${this.inputIds.length} entradas, recebido ${inputs.length}.`
      );
    }
    const inputMap = new Map<string, number>();
    this.inputIds.forEach((id, i) => inputMap.set(id, inputs[i]));
    const { outputs } = forwardDAG(this.neurons, this.synapses, inputMap);
    return this.outputIds.map((id) => outputs.get(id)?.activation ?? 0);
  }

  train(
    dataset: TrainingSample[],
    config: Partial<TrainingConfig> = {}
  ): TrainingResult {
    return trainNetwork(
      this.neurons,
      this.synapses,
      this.inputIds,
      this.outputIds,
      dataset,
      config
    );
  }

  evaluate(
    testDataset: TrainingSample[],
    lossFn: LossType = "mse",
    classificationThreshold = 0.5
  ): { averageLoss: number; accuracy: number; predictions: number[][] } {
    if (testDataset.length === 0) {
      return { averageLoss: 0, accuracy: 0, predictions: [] };
    }

    let lossSum = 0;
    let correct = 0;
    const predictions: number[][] = [];

    for (const sample of testDataset) {
      const pred = this.forward(sample.inputs);
      predictions.push(pred);
      lossSum += computeLoss(pred, sample.targets, lossFn);

      const allMatch = pred.every((p, idx) => {
        const predClass = p >= classificationThreshold ? 1 : 0;
        const targetClass = sample.targets[idx] >= classificationThreshold ? 1 : 0;
        return predClass === targetClass;
      });
      if (allMatch) correct++;
    }

    return {
      averageLoss: lossSum / testDataset.length,
      accuracy: correct / testDataset.length,
      predictions,
    };
  }
}

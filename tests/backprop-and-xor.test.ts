import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  applySGDUpdate,
  backpropagateSample,
  buildFeedforwardNetwork,
  forwardDAG,
  trainNetwork,
} from "../src/core/neural-core/index.js";

describe("Backpropagation, Gradientes Numéricos e XOR", () => {
  it("gradientes analíticos do Backpropagation coincidem com diferenças finitas em rede multicamada", () => {
    const mlp = buildFeedforwardNetwork([2, 3, 2], [
      "linear",
      "sigmoid",
      "sigmoid",
    ]);
    const inputMap = new Map<string, number>([
      [mlp.inputIds[0], 0.7],
      [mlp.inputIds[1], -0.4],
    ]);
    const targets = [0.9, 0.1];

    const bp = backpropagateSample(
      mlp.neurons,
      mlp.synapses,
      inputMap,
      mlp.outputIds,
      targets,
      { lossFn: "mse", gradientClip: 0 }
    );

    const eps = 1e-6;

    // Verifica todos os pesos sinápticos contra diferenças finitas centrais
    for (const syn of mlp.synapses) {
      const orig = syn.weight;

      syn.weight = orig + eps;
      const lossPlus = backpropagateSample(
        mlp.neurons,
        mlp.synapses,
        inputMap,
        mlp.outputIds,
        targets,
        { lossFn: "mse", gradientClip: 0 }
      ).loss;

      syn.weight = orig - eps;
      const lossMinus = backpropagateSample(
        mlp.neurons,
        mlp.synapses,
        inputMap,
        mlp.outputIds,
        targets,
        { lossFn: "mse", gradientClip: 0 }
      ).loss;

      syn.weight = orig;

      const numericalGrad = (lossPlus - lossMinus) / (2 * eps);
      const analyticalGrad = bp.synapseGradients.get(syn.id) ?? 0;

      assert.ok(
        Math.abs(numericalGrad - analyticalGrad) < 1e-5,
        `Gradiente de peso divergiu: numérico=${numericalGrad}, analítico=${analyticalGrad}`
      );
    }

    // Verifica todos os biases não-entrada contra diferenças finitas centrais
    for (const neuron of mlp.neurons) {
      if (inputMap.has(neuron.id)) continue;
      const orig = neuron.bias;

      neuron.bias = orig + eps;
      const lossPlus = backpropagateSample(
        mlp.neurons,
        mlp.synapses,
        inputMap,
        mlp.outputIds,
        targets,
        { lossFn: "mse", gradientClip: 0 }
      ).loss;

      neuron.bias = orig - eps;
      const lossMinus = backpropagateSample(
        mlp.neurons,
        mlp.synapses,
        inputMap,
        mlp.outputIds,
        targets,
        { lossFn: "mse", gradientClip: 0 }
      ).loss;

      neuron.bias = orig;

      const numericalGrad = (lossPlus - lossMinus) / (2 * eps);
      const analyticalGrad = bp.biasGradients.get(neuron.id) ?? 0;

      assert.ok(
        Math.abs(numericalGrad - analyticalGrad) < 1e-5,
        `Gradiente de bias divergiu: numérico=${numericalGrad}, analítico=${analyticalGrad}`
      );
    }
  });

  it("atualiza pesos via SGD reduzindo a perda em um passo", () => {
    const mlp = buildFeedforwardNetwork([2, 2, 1], [
      "linear",
      "sigmoid",
      "sigmoid",
    ]);
    const inputMap = new Map<string, number>([
      [mlp.inputIds[0], 1],
      [mlp.inputIds[1], 0],
    ]);
    const targets = [1];

    const before = backpropagateSample(
      mlp.neurons,
      mlp.synapses,
      inputMap,
      mlp.outputIds,
      targets
    );

    applySGDUpdate(
      mlp.neurons,
      mlp.synapses,
      before.synapseGradients,
      before.biasGradients,
      1,
      { learningRate: 0.5, gradientClip: 5 }
    );

    const after = backpropagateSample(
      mlp.neurons,
      mlp.synapses,
      inputMap,
      mlp.outputIds,
      targets
    );

    assert.ok(after.loss < before.loss);
  });

  it("aprende a função não linear XOR com Backpropagation + SGD", () => {
    const mlp = buildFeedforwardNetwork([2, 4, 1], [
      "linear",
      "sigmoid",
      "sigmoid",
    ]);
    const dataset = [
      { inputs: [0, 0], targets: [0] },
      { inputs: [0, 1], targets: [1] },
      { inputs: [1, 0], targets: [1] },
      { inputs: [1, 1], targets: [0] },
    ];

    const result = trainNetwork(
      mlp.neurons,
      mlp.synapses,
      mlp.inputIds,
      mlp.outputIds,
      dataset,
      {
        learningRate: 0.9,
        epochs: 3500,
        batchSize: 1,
        lossFn: "mse",
        stopLossThreshold: 0.005,
        gradientClip: 5.0,
      }
    );

    assert.ok(
      result.finalLoss < 0.02,
      `Perda XOR muito alta: ${result.finalLoss}`
    );

    for (const sample of dataset) {
      const inputMap = new Map<string, number>();
      mlp.inputIds.forEach((id, i) => inputMap.set(id, sample.inputs[i]));
      const { outputs } = forwardDAG(mlp.neurons, mlp.synapses, inputMap);
      const pred = outputs.get(mlp.outputIds[0])!.activation;
      const expected = sample.targets[0];
      assert.ok(
        Math.abs(pred - expected) < 0.2,
        `XOR [${sample.inputs}] esperado=${expected}, obtido=${pred}`
      );
    }
  });
});

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  MultilayerNetwork,
  ensureConceptNeuron,
  evaluateGeneralization,
  trainTestSplit,
  type TrainingSample,
} from "../src/core/neural-core/index.js";

describe("Generalização em Dados Não Vistos e Critério de Novidade", () => {
  it("separa treino e teste e generaliza classificação em amostras inéditas", () => {
    // Regra: x1 + x2 >= 1.0 => 1, caso contrário 0 (com margem clara)
    const allSamples: TrainingSample[] = [
      { inputs: [0.0, 0.0], targets: [0] },
      { inputs: [0.1, 0.2], targets: [0] },
      { inputs: [0.2, 0.1], targets: [0] },
      { inputs: [0.3, 0.2], targets: [0] },
      { inputs: [0.0, 0.5], targets: [0] },
      { inputs: [0.4, 0.1], targets: [0] },
      { inputs: [0.8, 0.8], targets: [1] },
      { inputs: [0.9, 0.6], targets: [1] },
      { inputs: [0.6, 0.9], targets: [1] },
      { inputs: [1.0, 0.5], targets: [1] },
      { inputs: [0.7, 0.7], targets: [1] },
      { inputs: [1.0, 1.0], targets: [1] },
    ];

    const { train, test } = trainTestSplit(allSamples, 0.33, false);
    const net = new MultilayerNetwork([2, 4, 1], [
      "linear",
      "sigmoid",
      "sigmoid",
    ]);

    net.train(train, {
      learningRate: 0.7,
      epochs: 1500,
      batchSize: 2,
      stopLossThreshold: 0.005,
    });

    const report = evaluateGeneralization(
      net.neurons,
      net.synapses,
      net.inputIds,
      net.outputIds,
      test
    );

    assert.equal(report.testSamples, test.length);
    assert.ok(
      report.accuracy >= 0.75,
      `Acurácia de generalização baixa: ${report.accuracy}`
    );
  });

  it("evita criar neurônios duplicados ou genéricos pelo critério de novidade", () => {
    const neurons = [];
    const rStop = ensureConceptNeuron(neurons, "coisa");
    assert.equal(rStop.created, false);

    const r1 = ensureConceptNeuron(neurons, "sintetizador");
    assert.equal(r1.created, true);

    // Plural/variação muito próxima não deve criar neurônio redundante
    const r2 = ensureConceptNeuron(neurons, "sintetizadores", {
      noveltyThreshold: 0.25,
    });
    assert.equal(r2.created, false);
    assert.equal(neurons.length, 1);

    // Conceito distinto tem alta novidade e cria novo neurônio
    const r3 = ensureConceptNeuron(neurons, "astronomia", {
      noveltyThreshold: 0.25,
    });
    assert.equal(r3.created, true);
    assert.equal(neurons.length, 2);
  });
});

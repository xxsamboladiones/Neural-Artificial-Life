import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  MultilayerNetwork,
  SigmoidPerceptron,
  backpropagateSample,
  computeLoss,
  createNeuron,
  createSynapse,
  sigmoid,
} from "../src/core/neural-core/index.js";
import { BrainStore } from "../server/store.js";

describe("Auditoria 0.4 — Sigmoid + BCE, Diferenças Finitas, AND e Persistência", () => {
  it("calcula z = x1*w1 + x2*w2 + b e sigmoid(z) sem reutilizar soma anterior", () => {
    const sp = new SigmoidPerceptron(2, { weights: [0.5, -1.2], bias: 0.3 });
    const z1 = sp.computeZ([2, 3]);
    assert.ok(Math.abs(z1 - (2 * 0.5 + 3 * -1.2 + 0.3)) < 1e-12);
    assert.ok(Math.abs(sigmoid(z1) - 1 / (1 + Math.exp(-z1))) < 1e-12);

    // Nova entrada deve calcular um novo z independente
    const z2 = sp.computeZ([4, 1]);
    assert.ok(Math.abs(z2 - (4 * 0.5 + 1 * -1.2 + 0.3)) < 1e-12);
    assert.notEqual(z1, z2);
  });

  it("gradientes analíticos Sigmoid + BCE coincidem com diferenças finitas", () => {
    const sp = new SigmoidPerceptron(2, { weights: [0.4, -0.7], bias: 0.2 });
    const inputs = [1.5, -0.8];
    const target = 1;
    const { dw, db } = sp.computeGradients(inputs, target);
    const eps = 1e-6;

    for (let i = 0; i < sp.weights.length; i++) {
      const orig = sp.weights[i];
      sp.weights[i] = orig + eps;
      const lossPlus = computeLoss([sp.predict(inputs)], [target], "bce");
      sp.weights[i] = orig - eps;
      const lossMinus = computeLoss([sp.predict(inputs)], [target], "bce");
      sp.weights[i] = orig;

      const numGrad = (lossPlus - lossMinus) / (2 * eps);
      assert.ok(
        Math.abs(numGrad - dw[i]) < 1e-6,
        `dw[${i}] divergiu: numérico=${numGrad}, analítico=${dw[i]}`
      );
    }

    const origB = sp.bias;
    sp.bias = origB + eps;
    const lossBPlus = computeLoss([sp.predict(inputs)], [target], "bce");
    sp.bias = origB - eps;
    const lossBMinus = computeLoss([sp.predict(inputs)], [target], "bce");
    sp.bias = origB;
    const numDb = (lossBPlus - lossBMinus) / (2 * eps);
    assert.ok(Math.abs(numDb - db) < 1e-6);

    // Também valida backpropagateSample com lossFn="bce" em MultilayerNetwork
    const mlp = new MultilayerNetwork([2, 3, 1], ["linear", "sigmoid", "sigmoid"]);
    const inMap = new Map<string, number>([
      [mlp.inputIds[0], 1.0],
      [mlp.inputIds[1], 0.0],
    ]);
    const bp = backpropagateSample(
      mlp.neurons,
      mlp.synapses,
      inMap,
      mlp.outputIds,
      [1],
      { lossFn: "bce", gradientClip: 0 }
    );
    for (const s of mlp.synapses) {
      const orig = s.weight;
      s.weight = orig + eps;
      const lp = backpropagateSample(mlp.neurons, mlp.synapses, inMap, mlp.outputIds, [1], {
        lossFn: "bce",
        gradientClip: 0,
      }).loss;
      s.weight = orig - eps;
      const lm = backpropagateSample(mlp.neurons, mlp.synapses, inMap, mlp.outputIds, [1], {
        lossFn: "bce",
        gradientClip: 0,
      }).loss;
      s.weight = orig;
      const ng = (lp - lm) / (2 * eps);
      const ag = bp.synapseGradients.get(s.id) ?? 0;
      assert.ok(Math.abs(ng - ag) < 1e-5);
    }
  });

  it("treina AND com Sigmoid + BCE + Gradient Descent, reduz perda e persiste no SQLite", () => {
    const andDataset = [
      { inputs: [0, 0], target: 0 },
      { inputs: [0, 1], target: 0 },
      { inputs: [1, 0], target: 0 },
      { inputs: [1, 1], target: 1 },
    ];

    const sp = new SigmoidPerceptron(2, {
      weights: [0.1, -0.1],
      bias: 0.0,
      learningRate: 1.0,
    });

    const result = sp.train(andDataset, {
      learningRate: 1.0,
      epochs: 800,
      batchSize: 4,
      stopLossThreshold: 0.02,
    });

    assert.ok(result.finalLoss < result.initialLoss);
    assert.ok(result.finalLoss < 0.05, `Perda final alta: ${result.finalLoss}`);

    const preSavePredictions = andDataset.map((s) => sp.predictWithDetails(s.inputs));
    for (let i = 0; i < andDataset.length; i++) {
      assert.equal(preSavePredictions[i].label, andDataset[i].target);
    }

    // Persistência real no SQLite + reinicialização + reprodutibilidade
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nb-04-persist-"));
    const dbPath = path.join(tmpDir, "and-model.sqlite");

    const x1 = createNeuron({ id: "x1", label: "and_x1", kind: "input", activationFn: "linear" });
    const x2 = createNeuron({ id: "x2", label: "and_x2", kind: "input", activationFn: "linear" });
    const out = createNeuron({
      id: "out",
      label: "and_out",
      kind: "output",
      bias: sp.bias,
      activationFn: "sigmoid",
    });
    const s1 = createSynapse({ source_id: x1.id, target_id: out.id, weight: sp.weights[0] });
    const s2 = createSynapse({ source_id: x2.id, target_id: out.id, weight: sp.weights[1] });

    const store1 = new BrainStore(dbPath);
    const state1 = store1.loadState();
    state1.neurons.push(x1, x2, out);
    state1.synapses.push(s1, s2);
    store1.saveState(state1);
    store1.close();

    // Reinicializa a partir do SQLite
    const store2 = new BrainStore(dbPath);
    const reloaded = store2.loadState();
    const outReloaded = reloaded.neurons.find((n) => n.id === "out")!;
    const w1Reloaded = reloaded.synapses.find((s) => s.source_id === "x1")!.weight;
    const w2Reloaded = reloaded.synapses.find((s) => s.source_id === "x2")!.weight;

    assert.equal(w1Reloaded, sp.weights[0]);
    assert.equal(w2Reloaded, sp.weights[1]);
    assert.equal(outReloaded.bias, sp.bias);

    const spReloaded = new SigmoidPerceptron(2, {
      weights: [w1Reloaded, w2Reloaded],
      bias: outReloaded.bias,
    });

    for (let i = 0; i < andDataset.length; i++) {
      const post = spReloaded.predictWithDetails(andDataset[i].inputs);
      assert.equal(post.probability, preSavePredictions[i].probability);
      assert.equal(post.label, andDataset[i].target);
    }

    store2.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });
});

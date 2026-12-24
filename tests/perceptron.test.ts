import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  Perceptron,
  bipolarStep,
  tanhActivation,
  tanhDerivative,
} from "../src/core/neural-core/index.js";

describe("Perceptron Clássico (Bruno Carloto, 2022) e Degrau Bipolar", () => {
  it("implementa degrau bipolar e tanh/derivada corretamente", () => {
    assert.equal(bipolarStep(-0.1), -1);
    assert.equal(bipolarStep(0), 1);
    assert.equal(bipolarStep(2.5), 1);

    assert.ok(Math.abs(tanhActivation(0)) < 1e-12);
    assert.ok(Math.abs(tanhDerivative(0) - 1) < 1e-12);
  });

  it("aprende a porta lógica AND", () => {
    const p = new Perceptron(2, { activationFn: "step", learningRate: 0.2 });
    const dataset = [
      { inputs: [0, 0], target: 0 },
      { inputs: [0, 1], target: 0 },
      { inputs: [1, 0], target: 0 },
      { inputs: [1, 1], target: 1 },
    ];
    const res = p.train(dataset, { maxEpochs: 50 });
    assert.equal(res.converged, true);
    assert.equal(res.stopReason, "zero_error");
    for (const s of dataset) {
      assert.equal(p.predict(s.inputs), s.target);
    }
  });

  it("aprende a porta lógica OR com degrau bipolar", () => {
    const p = new Perceptron(2, {
      activationFn: "bipolar_step",
      learningRate: 0.2,
    });
    const dataset = [
      { inputs: [0, 0], target: -1 },
      { inputs: [0, 1], target: 1 },
      { inputs: [1, 0], target: 1 },
      { inputs: [1, 1], target: 1 },
    ];
    const res = p.train(dataset, { maxEpochs: 50 });
    assert.equal(res.converged, true);
    for (const s of dataset) {
      assert.equal(p.predict(s.inputs), s.target);
    }
  });

  it("classifica dados linearmente separáveis com entradas negativas e diferentes taxas de aprendizagem", () => {
    // Regra linear: x1 + x2 > 0 => 1, senão 0
    const dataset = [
      { inputs: [-2, -1], target: 0 },
      { inputs: [-1, -2], target: 0 },
      { inputs: [-3, 1], target: 0 },
      { inputs: [2, 1], target: 1 },
      { inputs: [1, 3], target: 1 },
      { inputs: [3, -1], target: 1 },
    ];

    for (const lr of [0.05, 0.2, 0.5]) {
      const p = new Perceptron(2, { learningRate: lr });
      const res = p.train(dataset, { maxEpochs: 100 });
      assert.equal(res.converged, true, `Falhou na taxa ${lr}`);
      for (const s of dataset) {
        assert.equal(p.predict(s.inputs), s.target);
      }
    }
  });

  it("não promete convergência para XOR (problema não linearmente separável)", () => {
    const p = new Perceptron(2, { learningRate: 0.2 });
    const xor = [
      { inputs: [0, 0], target: 0 },
      { inputs: [0, 1], target: 1 },
      { inputs: [1, 0], target: 1 },
      { inputs: [1, 1], target: 0 },
    ];
    const res = p.train(xor, { maxEpochs: 30 });
    assert.equal(res.converged, false);
    assert.equal(res.stopReason, "max_epochs");
  });
});

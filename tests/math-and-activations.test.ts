import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  computeLoss,
  computeLossGradient,
  computeWeightedSum,
  relu,
  reluDerivative,
  runExperimentStep,
  sigmoid,
  sigmoidDerivative,
  step,
  stepDerivative,
} from "../src/core/neural-core/index.js";

describe("Matemática Básica, Ativações e Perda", () => {
  it("calcula soma ponderada com bias e reproduz exatamente o exemplo do laboratório", () => {
    const z = computeWeightedSum([2, 3], [0.5, -1], 0.5);
    assert.equal(z, -1.5);

    const reluOut = runExperimentStep({
      inputs: [2, 3],
      weights: [0.5, -1],
      bias: 0.5,
      activationFn: "relu",
    });
    assert.equal(reluOut.z, -1.5);
    assert.equal(reluOut.activation, 0);

    const sigOut = runExperimentStep({
      inputs: [2, 3],
      weights: [0.5, -1],
      bias: 0.5,
      activationFn: "sigmoid",
    });
    assert.equal(sigOut.z, -1.5);
    assert.ok(Math.abs(sigOut.activation - 0.1824255238) < 1e-6);
  });

  it("implementa Sigmoide, ReLU, Degrau e suas derivadas com estabilidade numérica", () => {
    assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
    assert.ok(Math.abs(sigmoidDerivative(0) - 0.25) < 1e-12);

    // Proteção contra overflow/NaN
    assert.equal(sigmoid(1000), 1);
    assert.ok(sigmoid(-1000) > 0 && sigmoid(-1000) < 1e-10);
    assert.equal(sigmoid(NaN), 0.5);

    assert.equal(relu(-5), 0);
    assert.equal(relu(3.5), 3.5);
    assert.equal(reluDerivative(-5), 0);
    assert.equal(reluDerivative(0), 0);
    assert.equal(reluDerivative(2), 1);

    assert.equal(step(-0.001), 0);
    assert.equal(step(0), 1);
    assert.equal(step(5), 1);
    assert.equal(stepDerivative(1), 0);
  });

  it("calcula perda MSE L = 1/2*(ŷ - y)² e gradiente ∂L/∂ŷ = ŷ - y", () => {
    const loss = computeLoss([0.8], [0.2], "mse");
    assert.ok(Math.abs(loss - 0.5 * 0.6 * 0.6) < 1e-12);

    const grad = computeLossGradient([0.8], [0.2], "mse");
    assert.ok(Math.abs(grad[0] - 0.6) < 1e-12);
  });
});

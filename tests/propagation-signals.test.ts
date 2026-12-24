import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  createNeuron,
  createSynapse,
  spreadActivation,
} from "../src/core/neural-core/index.js";

describe("Propagação associativa baseada em contribuição", () => {
  it("não considera a baseline da sigmoid como ativação recuperada", () => {
    const seed = createNeuron({ label: "semente" });
    const target = createNeuron({ label: "alvo" });
    const zeroWeight = createSynapse({
      source_id: seed.id,
      target_id: target.id,
      weight: 0,
    });

    const result = spreadActivation([seed, target], [zeroWeight], [seed.id], 1);

    assert.deepEqual(result.activated.map((neuron) => neuron.id), [seed.id]);
    assert.equal(target.activation, 0);
    assert.equal(result.signals.length, 1);
    assert.equal(result.signals[0].propagated, false);
    assert.equal(result.signals[0].stopReason, "insufficient_weighted_contribution");
  });

  it("preserva conexões fracas quando existe contribuição positiva mensurável", () => {
    const seed = createNeuron({ label: "semente" });
    const target = createNeuron({ label: "alvo" });
    const edge = createSynapse({
      source_id: seed.id,
      target_id: target.id,
      weight: 0.04,
    });

    const result = spreadActivation([seed, target], [edge], [seed.id], 1);
    const signal = result.signals[0];

    assert.ok(result.activated.some((neuron) => neuron.id === target.id));
    assert.ok(target.activation > 0.5);
    assert.ok(signal);
    assert.equal(signal.weightedContribution, 0.04);
    assert.equal(signal.sourceActivation, 1);
    assert.ok(signal.activationDelta > 0.005);
    assert.equal(signal.propagated, true);
    assert.equal(signal.stopReason, "propagated");
    assert.ok(Math.abs(signal.baselineActivation - 0.5) < 1e-12);
  });

  it("bloqueia contribuições positivas abaixo do limiar de mudança de ativação", () => {
    const seed = createNeuron({ label: "semente" });
    const target = createNeuron({ label: "alvo" });
    const weakEdge = createSynapse({
      source_id: seed.id,
      target_id: target.id,
      weight: 0.002,
    });

    const result = spreadActivation([seed, target], [weakEdge], [seed.id], 1);

    assert.equal(result.activated.some((neuron) => neuron.id === target.id), false);
    assert.equal(result.signals[0].propagated, false);
    assert.equal(result.signals[0].stopReason, "insufficient_activation_delta");
    assert.ok(result.signals[0].weightedContribution > 0.001);
    assert.ok(result.signals[0].activationDelta < 0.005);
  });

  it("calcula a baseline usando o bias individual do neurônio", () => {
    const seed = createNeuron({ label: "semente" });
    const target = createNeuron({ label: "alvo", bias: 1 });
    const edge = createSynapse({
      source_id: seed.id,
      target_id: target.id,
      weight: 0.12,
    });

    const result = spreadActivation([seed, target], [edge], [seed.id], 1);
    const expectedBaseline = 1 / (1 + Math.exp(-1));

    assert.ok(result.activated.some((neuron) => neuron.id === target.id));
    assert.ok(Math.abs(result.signals[0].baselineActivation - expectedBaseline) < 1e-12);
    assert.ok(result.signals[0].activationDelta > 0);
  });

  it("registra a contribuição individual de cada aresta em uma convergência", () => {
    const firstSeed = createNeuron({ label: "pista A" });
    const secondSeed = createNeuron({ label: "pista B" });
    const target = createNeuron({ label: "conceito convergente" });
    const firstEdge = createSynapse({
      source_id: firstSeed.id,
      target_id: target.id,
      weight: 0.04,
    });
    const secondEdge = createSynapse({
      source_id: secondSeed.id,
      target_id: target.id,
      weight: 0.04,
    });

    const result = spreadActivation(
      [firstSeed, secondSeed, target],
      [firstEdge, secondEdge],
      [firstSeed.id, secondSeed.id],
      1
    );

    assert.equal(result.signals.length, 2);
    assert.deepEqual(
      result.signals.map((signal) => signal.weightedContribution),
      [0.04, 0.04]
    );
    assert.ok(Math.abs(target.activation - (1 / (1 + Math.exp(-0.08)))) < 1e-12);
  });

  it("não propaga uma contribuição líquida inibitória como associação positiva", () => {
    const seed = createNeuron({ label: "semente" });
    const target = createNeuron({ label: "alvo" });
    const inhibitoryEdge = createSynapse({
      source_id: seed.id,
      target_id: target.id,
      weight: -0.2,
    });

    const result = spreadActivation([seed, target], [inhibitoryEdge], [seed.id], 1);

    assert.equal(result.activated.some((neuron) => neuron.id === target.id), false);
    assert.equal(result.signals.length, 1);
    assert.equal(result.signals[0].propagated, false);
    assert.equal(result.signals[0].stopReason, "insufficient_weighted_contribution");
  });

  it("continua propagando por múltiplos saltos quando cada etapa tem sinal real", () => {
    const first = createNeuron({ label: "origem" });
    const second = createNeuron({ label: "intermediário" });
    const third = createNeuron({ label: "destino" });
    const firstEdge = createSynapse({
      source_id: first.id,
      target_id: second.id,
      weight: 0.12,
    });
    const secondEdge = createSynapse({
      source_id: second.id,
      target_id: third.id,
      weight: 0.12,
    });

    const result = spreadActivation(
      [first, second, third],
      [firstEdge, secondEdge],
      [first.id],
      2
    );

    assert.ok(result.activated.some((neuron) => neuron.id === second.id));
    assert.ok(result.activated.some((neuron) => neuron.id === third.id));
    assert.deepEqual(result.signals.map((signal) => signal.step), [1, 2]);
  });

  it("aplica a comparação com baseline também a funções tanh e ReLU", () => {
    const seed = createNeuron({ label: "semente" });
    const tanhTarget = createNeuron({
      label: "tanh",
      activationFn: "tanh",
      bias: 0,
    });
    const reluTarget = createNeuron({
      label: "relu",
      activationFn: "relu",
      bias: 2,
    });
    const edges = [
      createSynapse({ source_id: seed.id, target_id: tanhTarget.id, weight: 0.1 }),
      createSynapse({ source_id: seed.id, target_id: reluTarget.id, weight: 0.1 }),
    ];

    const result = spreadActivation(
      [seed, tanhTarget, reluTarget],
      edges,
      [seed.id],
      1
    );

    assert.ok(result.activated.some((neuron) => neuron.id === tanhTarget.id));
    assert.ok(result.activated.some((neuron) => neuron.id === reluTarget.id));
    const reluSignal = result.signals.find((signal) => signal.to === reluTarget.id);
    assert.equal(reluSignal?.baselineActivation, 2);
    assert.ok((reluSignal?.activationDelta ?? 0) > 0);
  });
});


describe("Trilhas explicáveis da propagação", () => {
  it("retém a rota completa da semente até o conceito recuperado", () => {
    const seed = createNeuron({ label: "jogo" });
    const middle = createNeuron({ label: "estratégia" });
    const target = createNeuron({ label: "Minecraft" });
    const first = createSynapse({
      source_id: seed.id,
      target_id: middle.id,
      weight: 0.4,
    });
    const second = createSynapse({
      source_id: middle.id,
      target_id: target.id,
      weight: 0.3,
    });

    const result = spreadActivation(
      [seed, middle, target],
      [first, second],
      [seed.id],
      2
    );

    const targetTrace = result.traces.find((trace) => trace.neuronId === target.id);
    assert.ok(targetTrace);
    assert.equal(targetTrace.isSeed, false);
    assert.ok(targetTrace.paths.some((path) =>
      path.neuronIds.join("::") === [seed.id, middle.id, target.id].join("::")
    ));
    assert.ok(targetTrace.paths.some((path) =>
      path.labels.join(" → ") === "jogo → estratégia → Minecraft"
    ));
    assert.ok(Math.abs(targetTrace.paths[0].pathWeightProduct - 0.12) < 1e-12);
  });

  it("não registra ciclos repetindo um neurônio na mesma trilha", () => {
    const seed = createNeuron({ label: "semente" });
    const a = createNeuron({ label: "A" });
    const b = createNeuron({ label: "B" });
    const edges = [
      createSynapse({ source_id: seed.id, target_id: a.id, weight: 0.5 }),
      createSynapse({ source_id: a.id, target_id: b.id, weight: 0.5 }),
      createSynapse({ source_id: b.id, target_id: a.id, weight: 0.5 }),
    ];

    const result = spreadActivation([seed, a, b], edges, [seed.id], 4);
    for (const trace of result.traces) {
      for (const path of trace.paths) {
        assert.equal(new Set(path.neuronIds).size, path.neuronIds.length);
      }
    }
  });

  it("preserva mais de um caminho quando duas pistas convergem", () => {
    const seedA = createNeuron({ label: "jogo" });
    const seedB = createNeuron({ label: "entretenimento" });
    const target = createNeuron({ label: "Minecraft" });
    const edges = [
      createSynapse({ source_id: seedA.id, target_id: target.id, weight: 0.4 }),
      createSynapse({ source_id: seedB.id, target_id: target.id, weight: 0.3 }),
    ];

    const result = spreadActivation(
      [seedA, seedB, target],
      edges,
      [seedA.id, seedB.id],
      1
    );
    const trace = result.traces.find((item) => item.neuronId === target.id);
    assert.ok(trace);
    assert.equal(trace.paths.length, 2);
    assert.deepEqual(
      new Set(trace.paths.map((path) => path.labels[0])),
      new Set(["jogo", "entretenimento"])
    );
  });
});

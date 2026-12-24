import assert from "node:assert/strict";
import test from "node:test";
import { BrainStore } from "../server/store.js";
import { DEFAULT_NETWORK_CONFIG, LearningEngine, type BrainState } from "../src/core/neural-core/learning-engine.js";
import { applyHomeostasis } from "../src/core/neural-core/homeostasis.js";
import { createNeuron } from "../src/core/neural-core/neuron.js";
import { createSynapse } from "../src/core/neural-core/synapse.js";
import { reinforceRelationWithEvidence } from "../src/core/neural-core/cognitive-architecture.js";
import { predictAssociatedConcepts, evaluateMaskedRecovery } from "../src/core/neural-core/associative-memory.js";

function emptyState(): BrainState {
  return {
    neurons: [],
    synapses: [],
    experiences: [],
    lossHistory: [],
    evaluations: [],
    trainingExamples: [],
    config: { ...DEFAULT_NETWORK_CONFIG },
  };
}

test("remove rótulos conceituais inválidos ao carregar a rede e preserva as conexões válidas", () => {
  const sol = createNeuron({ label: "Sol" });
  const star = createNeuron({ label: "estrela" });
  const invalidSentence = createNeuron({ label: "O Sol é uma estrela" });
  const invalidMixedScript = createNeuron({ label: "gás巨星" });
  const goodEdge = createSynapse({ source_id: sol.id, target_id: star.id });
  const invalidSentenceEdge = createSynapse({ source_id: invalidSentence.id, target_id: star.id });
  const invalidMixedScriptEdge = createSynapse({ source_id: invalidMixedScript.id, target_id: star.id });

  const engine = new LearningEngine({
    neurons: [sol, star, invalidSentence, invalidMixedScript],
    synapses: [goodEdge, invalidSentenceEdge, invalidMixedScriptEdge],
  });

  assert.deepEqual(engine.state.neurons.map((neuron) => neuron.id), [sol.id, star.id]);
  assert.deepEqual(engine.state.synapses.map((synapse) => synapse.id), [goodEdge.id]);
});

test("SQLite snapshot removes stale rows and applies pruning to the in-memory state", () => {
  const store = new BrainStore(":memory:");
  try {
    const a = createNeuron({ label: "conceito A" });
    const b = createNeuron({ label: "conceito B" });
    const weak = createSynapse({
      source_id: a.id,
      target_id: b.id,
      weight: 0.002,
    });
    const state = emptyState();
    state.neurons = [a, b];
    state.synapses = [weak];

    store.saveState(state, { pruneWeakThreshold: 0.004 });

    assert.equal(state.synapses.length, 0, "pruning must update RAM before persistence");
    assert.equal(store.loadState().synapses.length, 0);

    state.neurons = [a];
    store.saveState(state);
    const restored = store.loadState();

    assert.deepEqual(restored.neurons.map((neuron) => neuron.id), [a.id]);
    assert.equal(restored.synapses.length, 0, "removed network elements must not remain in SQLite");
  } finally {
    store.close();
  }
});

test("synthetic concept-presence activation does not shift bias, but weights remain bounded", () => {
  const neuron = createNeuron({ label: "conceito observado", bias: 0, activation: 1 });
  const synapse = createSynapse({
    source_id: neuron.id,
    target_id: "other-neuron",
    weight: 8,
  });

  const result = applyHomeostasis([neuron], [synapse], { adjustBias: false });

  assert.equal(neuron.bias, 0);
  assert.equal(result.adjustedNeurons, 0);
  assert.equal(synapse.weight, 5);
  assert.equal(result.clampedSynapses, 1);
});

test("retrieval atualiza só ativação transitória; históricos e pesos ficam intactos", () => {
  const seed = createNeuron({ label: "semente", activation: 0.37, bias: 0.2 });
  const target = createNeuron({ label: "alvo", activation: 0.62, bias: -0.1 });
  seed.z = 0.41;
  target.z = -0.23;
  const edge = createSynapse({ source_id: seed.id, target_id: target.id, weight: 1.2, uses: 2 });
  const engine = new LearningEngine({ neurons: [seed, target], synapses: [edge] });
  const snapshot = () => engine.state.neurons.map((neuron) => ({
    id: neuron.id,
    activationHistory: [...neuron.activationHistory],
    learningHistory: [...neuron.learningHistory],
  }));
  const weightBefore = edge.weight;
  const before = snapshot();
  engine.activateByLabels(["semente"]);
  engine.activateByLabels(["semente"], 2, true);
  predictAssociatedConcepts(engine.state.neurons, engine.state.synapses, ["semente"]);
  assert.deepEqual(snapshot(), before);
  assert.equal(edge.weight, weightBefore);
  assert.equal(edge.uses, 2);
});

test("presença em experiência não falsifica a ativação neural", () => {
  const engine = new LearningEngine();
  engine.processExperience("Gosto de música e sintetizadores", ["música", "sintetizadores"], []);
  for (const neuron of engine.state.neurons) {
    assert.equal(neuron.activation, 0);
    assert.equal(neuron.activationHistory.length, 0);
  }
});

test("only literal user evidence can enter the durable factual channel", () => {
  const synapse = createSynapse({ source_id: "source", target_id: "target", weight: 0.2 });
  const rejected = reinforceRelationWithEvidence(synapse, {
    relation: "tem característica", experienceId: "assistant-claim",
    evidenceText: "Cachorro tem asas", evidenceSource: "assistant",
  });
  assert.equal(rejected.updated, false);
  assert.equal(synapse.knowledgeEvidence?.length ?? 0, 0);
  const accepted = reinforceRelationWithEvidence(synapse, {
    relation: "tem característica", experienceId: "user-claim",
    evidenceText: "Cachorro tem quatro patas", evidenceSource: "user",
  });
  assert.equal(accepted.updated, true);
  assert.equal(synapse.knowledgeEvidence?.[0]?.evidenceSource, "user");
});

test("relations omitidas e array vazio usam a mesma rotina de aprendizado", () => {
  const omitted = new LearningEngine();
  const empty = new LearningEngine();
  const text = "Gosto de música e sintetizadores";
  const concepts = ["música", "sintetizadores"];
  omitted.processExperience(text, concepts);
  empty.processExperience(text, concepts, []);
  const normalize = (engine: LearningEngine) => engine.state.synapses.map((edge) => ({
    source: engine.state.neurons.find((neuron) => neuron.id === edge.source_id)?.label,
    target: engine.state.neurons.find((neuron) => neuron.id === edge.target_id)?.label,
    weight: edge.weight, uses: edge.uses,
  })).sort((a, b) => `${a.source}:${a.target}`.localeCompare(`${b.source}:${b.target}`));
  assert.deepEqual(normalize(omitted), normalize(empty));
});

test("avaliação held-out é marcada como externa e não altera a rede viva", () => {
  const seed = createNeuron({ label: "semente", activation: 0.31 });
  const target = createNeuron({ label: "destino", activation: 0.54 });
  const edge = createSynapse({ source_id: seed.id, target_id: target.id, weight: 1.1 });
  const before = [seed, target].map((neuron) => ({
    activation: neuron.activation, z: neuron.z, last_active: neuron.last_active,
    history: [...neuron.activationHistory],
  }));
  const result = evaluateMaskedRecovery([seed, target], [edge], ["semente"], "destino", "held_out");
  assert.equal(result.evaluationSource, "held_out");
  assert.deepEqual([seed, target].map((neuron) => ({
    activation: neuron.activation, z: neuron.z, last_active: neuron.last_active,
    history: [...neuron.activationHistory],
  })), before);
});

test("SQLite preserves evidence provenance, evaluation split and app state across reload", () => {
  const store = new BrainStore(":memory:");
  try {
    const a = createNeuron({ label: "cachorro" });
    const b = createNeuron({ label: "quatro patas" });
    const edge = createSynapse({ source_id: a.id, target_id: b.id });
    edge.knowledgeEvidence = [{
      relationType: "tem característica", confidence: 0.9, sourceExperienceId: "user-exp",
      evidenceText: "Cachorro tem quatro patas", evidenceSource: "user",
      timestamp: new Date().toISOString(),
    }];
    const state = emptyState();
    state.neurons = [a, b];
    state.synapses = [edge];
    state.experiences = [{ id: "user-exp", input: "Cachorro tem quatro patas", concepts: ["cachorro", "quatro patas"], created_at: new Date().toISOString() }];
    state.evaluations = [{
      id: "holdout-1", taskType: "masked_recovery", cueConcepts: ["cachorro"],
      expectedConcept: "quatro patas", predictedConcepts: ["quatro patas"],
      category: "correct_prediction", confidence: 0.8, timestamp: new Date().toISOString(),
      evaluationSource: "held_out",
    }];
    store.saveState(state);
    store.setAppState("model-test", { weights: [0.1, 0.2], active: true });
    const restored = store.loadState();
    assert.deepEqual(restored.synapses[0].knowledgeEvidence, edge.knowledgeEvidence);
    assert.equal(restored.evaluations[0].evaluationSource, "held_out");
    assert.deepEqual(store.getAppState("model-test"), { weights: [0.1, 0.2], active: true });
    assert.equal(store.getSchemaVersion(), 5);
  } finally {
    store.close();
  }
});

test("homeostasis can still adjust bias when given a genuine activity sample", () => {
  const neuron = createNeuron({ label: "neurônio ativo", bias: 0, activation: 1 });

  applyHomeostasis([neuron], [], { adjustBias: true });

  assert.ok(neuron.bias < 0);
});

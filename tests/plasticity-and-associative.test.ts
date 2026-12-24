import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  LearningEngine,
  applyHebbianPlasticity,
  applySynapticDecay,
  createNeuron,
  createSynapse,
  ensureConceptNeuron,
  evaluateMaskedRecovery,
  findSharedRelations,
  findRelationsForSubjects,
  predictAssociatedConcepts,
  pruneUnimportantIsolatedNeurons,
  pruneWeakSynapses,
  projectKnowledgeGraph,
  recognizeObjectByFeatures,
  reinforceRelationWithEvidence,
} from "../src/core/neural-core/index.js";

describe("Plasticidade Sináptica, Crescimento Dinâmico e Memória Associativa", () => {
  it("aplica aprendizado Hebbiano Δw = η*xᵢ*xⱼ com normalização L2", () => {
    const a = createNeuron({ label: "sol", activation: 1 });
    const b = createNeuron({ label: "calor", activation: 1 });
    const c = createNeuron({ label: "luz", activation: 1 });
    const s1 = createSynapse({ source_id: a.id, target_id: b.id, weight: 0.9 });
    const s2 = createSynapse({ source_id: c.id, target_id: b.id, weight: 0.9 });

    const neuronMap = new Map([
      [a.id, a],
      [b.id, b],
      [c.id, c],
    ]);
    const activeIds = new Set([a.id, b.id, c.id]);

    applyHebbianPlasticity([s1, s2], neuronMap, activeIds, {
      learningRate: 0.5,
      maxWeightNorm: 1.0,
      maxSingleWeight: 2.0,
    });

    const norm = Math.sqrt(s1.weight * s1.weight + s2.weight * s2.weight);
    assert.ok(norm <= 1.00001, `Norma L2 excedeu limite: ${norm}`);
  });

  it("aplica decaimento sináptico e remove apenas conexões muito fracas", () => {
    const sStrong = createSynapse({
      source_id: "1",
      target_id: "2",
      weight: 0.8,
    });
    const sWeak = createSynapse({
      source_id: "1",
      target_id: "3",
      weight: 0.005,
    });

    applySynapticDecay([sStrong, sWeak], 0.1, 0);
    assert.ok(sStrong.weight < 0.8);

    const { remaining, removedCount } = pruneWeakSynapses(
      [sStrong, sWeak],
      0.01
    );
    assert.equal(removedCount, 1);
    assert.equal(remaining.length, 1);
    assert.equal(remaining[0].id, sStrong.id);
  });

  it("cria neurônios respeitando limites e protege neurônios importantes na remoção", () => {
    const neurons = [];
    const r1 = ensureConceptNeuron(neurons, "música", { maxNeurons: 2 });
    const r2 = ensureConceptNeuron(neurons, "piano", { maxNeurons: 2 });
    const r3 = ensureConceptNeuron(neurons, "jazz", { maxNeurons: 2 });

    assert.equal(r1.created, true);
    assert.equal(r2.created, true);
    assert.equal(r3.created, false);
    assert.equal(neurons.length, 2);

    neurons[0].importance = 0.8; // importante
    neurons[1].importance = 0.1; // baixa importância

    const { remaining, removedCount } = pruneUnimportantIsolatedNeurons(
      neurons,
      [],
      0.35
    );
    assert.equal(removedCount, 1);
    assert.equal(remaining.length, 1);
    assert.equal(remaining[0].label, "música");
  });

  it("aprende associações continuamente, avalia recuperação mascarada e generaliza", () => {
    const engine = new LearningEngine();

    // Antes do aprendizado, associação é desconhecida
    const before = evaluateMaskedRecovery(
      engine.state.neurons,
      engine.state.synapses,
      ["café", "manhã"],
      "energia"
    );
    assert.equal(before.category, "unknown_association");

    // Repete experiências associativas
    for (let i = 0; i < 6; i++) {
      engine.processExperience("Tomo café de manhã para ter energia", [
        "café",
        "manhã",
        "energia",
      ]);
    }

    // Após aprendizado, deve recuperar "energia" a partir de ["café", "manhã"]
    const after = evaluateMaskedRecovery(
      engine.state.neurons,
      engine.state.synapses,
      ["café", "manhã"],
      "energia"
    );
    assert.ok(
      after.category === "correct_prediction" ||
        after.category === "recovered_association",
      `Esperado recuperação, obtido: ${after.category}`
    );

    // Generalização com pista parcial ("café")
    const predictions = predictAssociatedConcepts(
      engine.state.neurons,
      engine.state.synapses,
      ["café"],
      5
    );
    const labels = predictions.map((p) => p.label);
    assert.ok(labels.includes("energia"));
    assert.ok(labels.includes("manhã"));
  });

  it("cria apenas sinapses direcionais para relações explícitas no fluxo novo", () => {
    const engine = new LearningEngine();
    engine.processExperience(
      "Minecraft é um jogo de computador",
      ["Minecraft", "jogo de computador", "computador"],
      [{ source: "Minecraft", relation: "é um tipo de", target: "jogo de computador", evidenceText: "Minecraft é um jogo de computador", evidenceSource: "user" }]
    );

    const source = engine.state.neurons.find((n) => n.label === "Minecraft");
    const target = engine.state.neurons.find((n) => n.label === "jogo de computador");
    assert.ok(source && target);
    const explicitSynapses = engine.state.synapses.filter((synapse) =>
      synapse.changeHistory.some((entry) => entry.reason.startsWith("explicit_relation:"))
    );
    assert.equal(explicitSynapses.length, 1);
    assert.equal(explicitSynapses[0].source_id, source.id);
    assert.equal(explicitSynapses[0].target_id, target.id);
  });

  it("não inventa conexões quando nenhuma relação explícita foi extraída", () => {
    const engine = new LearningEngine();
    engine.processExperience(
      "Minecraft computadores jogos",
      ["Minecraft", "computadores", "jogos"],
      []
    );
    assert.ok(engine.state.synapses.length > 0, "coocorrências devem criar apenas caminhos associativos candidatos");
    assert.equal(
      engine.state.synapses.some((synapse) =>
        synapse.changeHistory.some((entry) => entry.reason.startsWith("explicit_relation:"))
      ),
      false
    );
  });

  it("ignora conexões antigas de coocorrência ao recuperar relações explícitas", () => {
    const a = createNeuron({ label: "Minecraft" });
    const legacy = createNeuron({ label: "computadores" });
    const explicit = createNeuron({ label: "jogo de computador" });
    const legacyEdge = createSynapse({
      source_id: a.id, target_id: legacy.id, weight: 0.9,
    });
    const explicitEdge = createSynapse({
      source_id: a.id,
      target_id: explicit.id,
      weight: 0.9,
      changeHistory: [{
        timestamp: new Date().toISOString(),
        weightBefore: 0.8,
        weightAfter: 0.9,
        delta: 0.1,
        reason: "explicit_relation:é um tipo de",
      }],
    });
    const predictions = predictAssociatedConcepts(
      [a, legacy, explicit],
      [legacyEdge, explicitEdge],
      ["Minecraft"],
      5,
      true
    ).map((item) => item.label);

    assert.deepEqual(predictions, ["jogo de computador"]);
  });
  it("projeta somente relações tipadas na memória em formato de grafo de conhecimento", () => {
    const subject = createNeuron({ label: "Minecraft" });
    const target = createNeuron({ label: "jogo de computador" });
    const unrelated = createNeuron({ label: "computador" });
    const typed = createSynapse({ source_id: subject.id, target_id: target.id });
    const cooccurrence = createSynapse({ source_id: subject.id, target_id: unrelated.id });
    reinforceRelationWithEvidence(typed, {
      relation: "é um tipo de",
      experienceId: "experience-1",
      evidenceText: "Minecraft é um jogo de computador",
      evidenceSource: "user",
    });

    const graph = projectKnowledgeGraph(
      [subject, target, unrelated],
      [typed, cooccurrence]
    );
    assert.equal(graph.atoms.length, 3);
    assert.equal(graph.links.length, 1);
    assert.equal(graph.links[0].relation, "é um tipo de");
    assert.equal(graph.links[0].evidenceCount, 1);
  });

  it("aplica plasticidade com retornos decrescentes e não duplica a mesma experiência", () => {
    const synapse = createSynapse({
      source_id: "minecraft",
      target_id: "jogo",
      weight: 0.1,
    });
    const first = reinforceRelationWithEvidence(synapse, {
      relation: "é um tipo de",
      experienceId: "exp-1",
      evidenceText: "Minecraft é um jogo",
      evidenceSource: "user",
    });
    const repeated = reinforceRelationWithEvidence(synapse, {
      relation: "é um tipo de",
      experienceId: "exp-1",
    });
    const second = reinforceRelationWithEvidence(synapse, {
      relation: "é um tipo de",
      experienceId: "exp-2",
      evidenceText: "Minecraft é um jogo",
      evidenceSource: "user",
    });

    assert.equal(first.updated, true);
    assert.equal(repeated.updated, false);
    assert.equal(second.updated, true);
    assert.ok(second.delta < first.delta);
    assert.equal(synapse.changeHistory.filter((entry) => entry.relationType).length, 2);
  });

  it("reconhece objetos por conjunto de características e relações, não por coocorrência", () => {
    const cat = createNeuron({ label: "gato" });
    const whiskers = createNeuron({ label: "bigodes" });
    const orange = createNeuron({ label: "laranja" });
    const car = createNeuron({ label: "carro" });
    const wheel = createNeuron({ label: "roda" });
    const synapses = [
      createSynapse({ source_id: cat.id, target_id: whiskers.id }),
      createSynapse({ source_id: cat.id, target_id: orange.id }),
      createSynapse({ source_id: car.id, target_id: wheel.id }),
    ];
    reinforceRelationWithEvidence(synapses[0], {
      relation: "tem característica",
      experienceId: "cat-1",
      evidenceText: "Gato tem bigodes",
      evidenceSource: "user",
    });
    reinforceRelationWithEvidence(synapses[1], {
      relation: "tem cor",
      experienceId: "cat-2",
      evidenceText: "Gato tem cor laranja",
      evidenceSource: "user",
    });
    reinforceRelationWithEvidence(synapses[2], {
      relation: "tem parte",
      experienceId: "car-1",
      evidenceText: "Carro tem roda",
      evidenceSource: "user",
    });

    const result = recognizeObjectByFeatures(
      [cat, whiskers, orange, car, wheel],
      synapses,
      [
        { relation: "tem característica", target: "bigodes" },
        { relation: "tem cor", target: "laranja" },
      ]
    );
    assert.equal(result[0].object, "gato");
    assert.equal(result[0].score, 1);
    assert.equal(result.some((item) => item.object === "carro"), false);
  });

  it("recupera somente propriedades explicitamente compartilhadas por todos os sujeitos", () => {
    const dog = createNeuron({ label: "cachorro" });
    const cat = createNeuron({ label: "gato" });
    const legs = createNeuron({ label: "quatro patas" });
    const fur = createNeuron({ label: "pelagem" });
    const dogLegs = createSynapse({ source_id: dog.id, target_id: legs.id });
    const catLegs = createSynapse({ source_id: cat.id, target_id: legs.id });
    const dogFur = createSynapse({ source_id: dog.id, target_id: fur.id });

    reinforceRelationWithEvidence(dogLegs, {
      relation: "tem característica", experienceId: "dog-fact-1", confidence: 0.9, evidenceText: "Cachorro tem quatro patas", evidenceSource: "user",
    });
    reinforceRelationWithEvidence(catLegs, {
      relation: "tem característica", experienceId: "cat-fact-1", confidence: 0.8, evidenceText: "Gato tem quatro patas", evidenceSource: "user",
    });
    reinforceRelationWithEvidence(dogFur, {
      relation: "tem característica", experienceId: "dog-fact-2", confidence: 0.9, evidenceText: "Cachorro tem pelagem", evidenceSource: "user",
    });

    const shared = findSharedRelations(
      [dog, cat, legs, fur],
      [dogLegs, catLegs, dogFur],
      ["cachorros", "gatos"]
    );

    assert.equal(shared.length, 1);
    assert.equal(shared[0].relation, "tem característica");
    assert.equal(shared[0].object, "quatro patas");
    assert.deepEqual(shared[0].subjects, ["cachorro", "gato"]);
  });

  it("não trata coocorrência ou uma relação de apenas um sujeito como conhecimento compartilhado", () => {
    const dog = createNeuron({ label: "cachorro" });
    const cat = createNeuron({ label: "gato" });
    const legs = createNeuron({ label: "quatro patas" });
    const dogOnly = createSynapse({ source_id: dog.id, target_id: legs.id });
    const cooccurrence = createSynapse({ source_id: cat.id, target_id: legs.id });
    reinforceRelationWithEvidence(dogOnly, {
      relation: "tem característica", experienceId: "dog-fact", confidence: 0.9, evidenceText: "Cachorro tem quatro patas", evidenceSource: "user",
    });

    assert.deepEqual(
      findSharedRelations([dog, cat, legs], [dogOnly, cooccurrence], ["cachorro", "gato"]),
      []
    );
  });

  it("recupera relações individuais e normaliza plural, artigos e predicados equivalentes", () => {
    const dog = createNeuron({ label: "O cachorro" });
    const cat = createNeuron({ label: "gato" });
    const legs = createNeuron({ label: "quatro patas" });
    const dogFact = createSynapse({ source_id: dog.id, target_id: legs.id });
    const catFact = createSynapse({ source_id: cat.id, target_id: legs.id });
    reinforceRelationWithEvidence(dogFact, {
      relation: "tem", experienceId: "dog-legs", confidence: 0.9, evidenceText: "O cachorro tem quatro patas", evidenceSource: "user",
    });
    reinforceRelationWithEvidence(catFact, {
      relation: "possui", experienceId: "cat-legs", confidence: 0.8, evidenceText: "O gato possui quatro patas", evidenceSource: "user",
    });

    const individual = findRelationsForSubjects(
      [dog, cat, legs], [dogFact, catFact], ["cachorros", "gatos"]
    );
    const shared = findSharedRelations(
      [dog, cat, legs], [dogFact, catFact], ["cachorros", "gatos"]
    );

    assert.equal(individual.length, 2);
    assert.equal(shared.length, 1);
    assert.equal(shared[0].object, "quatro patas");
  });

  it("descarta relações antigas cujos extremos não aparecem na experiência de origem", () => {
    const dog = createNeuron({ label: "cachorro" });
    const cat = createNeuron({ label: "gato" });
    const fur = createNeuron({ label: "pelagem" });
    const dogFact = createSynapse({ source_id: dog.id, target_id: fur.id });
    const catFact = createSynapse({ source_id: cat.id, target_id: fur.id });
    reinforceRelationWithEvidence(dogFact, {
      relation: "tem característica", experienceId: "old-question-dog",
    });
    reinforceRelationWithEvidence(catFact, {
      relation: "tem característica", experienceId: "old-question-cat",
    });

    const originalInputs = new Map([
      ["old-question-dog", "O que um cachorro e um gato têm em comum?"],
      ["old-question-cat", "O que um cachorro e um gato têm em comum?"],
    ]);
    assert.deepEqual(
      findSharedRelations([dog, cat, fur], [dogFact, catFact], ["cachorro", "gato"], originalInputs),
      []
    );
  });

});

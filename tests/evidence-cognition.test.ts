import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  createNeuron,
  createSynapse,
  reinforceRelationWithEvidence,
  queryKnowledgeFacts,
  recognizeWithEvidence,
  previewStructuralEvolution,
  projectKnowledgeGraph,
} from "../src/core/neural-core/index.js";

describe("Cognitive Evidence Engine", () => {
  it("consulta fatos por padrão e exige proveniência que contenha os dois extremos", () => {
    const dog = createNeuron({ label: "cachorro" });
    const cat = createNeuron({ label: "gato" });
    const paws = createNeuron({ label: "quatro patas" });
    const dogEdge = createSynapse({ source_id: dog.id, target_id: paws.id });
    const catEdge = createSynapse({ source_id: cat.id, target_id: paws.id });
    reinforceRelationWithEvidence(dogEdge, {
      relation: "tem característica", experienceId: "dog-paws", confidence: 0.9, evidenceText: "O cachorro tem quatro patas.", evidenceSource: "user"
    });
    reinforceRelationWithEvidence(catEdge, {
      relation: "possui característica", experienceId: "cat-paws", confidence: 0.8, evidenceText: "O gato possui quatro patas.", evidenceSource: "user"
    });
    const experiences = [
      { id: "dog-paws", input: "O cachorro tem quatro patas.", concepts: ["cachorro", "quatro patas"] },
      { id: "cat-paws", input: "O gato possui quatro patas.", concepts: ["gato", "quatro patas"] },
    ];

    const facts = queryKnowledgeFacts(
      [dog, cat, paws], [dogEdge, catEdge], experiences,
      { subject: "cachorros", object: "quatro patas" }
    );
    assert.equal(facts.length, 1);
    assert.equal(facts[0].subject, "cachorro");
    assert.equal(facts[0].evidenceCount, 1);
    assert.equal(facts[0].confidence, 0.9);

    const rejected = queryKnowledgeFacts(
      [dog, cat, paws], [dogEdge], [
        { id: "dog-paws", input: "O cachorro e o gato foram citados.", concepts: [] },
      ]
    );
    assert.equal(rejected.length, 0);
  });

  it("combina evidências de canais independentes para reconhecer um objeto", () => {
    const dog = createNeuron({ label: "cachorro" });
    const fur = createNeuron({ label: "pelagem" });
    const brown = createNeuron({ label: "marrom" });
    const paws = createNeuron({ label: "quatro patas" });
    const car = createNeuron({ label: "carro" });
    const wheels = createNeuron({ label: "rodas" });
    const edges = [
      createSynapse({ source_id: dog.id, target_id: fur.id }),
      createSynapse({ source_id: dog.id, target_id: brown.id }),
      createSynapse({ source_id: dog.id, target_id: paws.id }),
      createSynapse({ source_id: car.id, target_id: wheels.id }),
    ];
    const relations = [
      ["tem característica", "dog-fur", 0.9, "Cachorro tem pelagem."],
      ["tem cor", "dog-color", 0.8, "Cachorro tem cor marrom."],
      ["tem parte", "dog-paws", 0.9, "Cachorro tem quatro patas."],
      ["tem parte", "car-wheels", 0.95, "Carro tem rodas."],
    ] as const;
    relations.forEach(([relation, id, confidence, evidenceText], index) =>
      reinforceRelationWithEvidence(edges[index], {
        relation, experienceId: id, confidence, evidenceText, evidenceSource: "user",
      })
    );
    const experiences = [
      { id: "dog-fur", input: "Cachorro tem pelagem.", concepts: [] },
      { id: "dog-color", input: "Cachorro tem cor marrom.", concepts: [] },
      { id: "dog-paws", input: "Cachorro tem quatro patas.", concepts: [] },
      { id: "car-wheels", input: "Carro tem rodas.", concepts: [] },
    ];

    const results = recognizeWithEvidence(
      [dog, fur, brown, paws, car, wheels], edges, experiences,
      [
        { relation: "tem característica", target: "pelagem", channel: "structure" },
        { relation: "tem cor", target: "marrom", channel: "appearance" },
        { relation: "tem parte", target: "quatro patas", channel: "structure" },
      ]
    );
    assert.equal(results[0].object, "cachorro");
    assert.ok(results[0].score > 0.9);
    assert.equal(results[0].channels.length, 2);
    assert.equal(results[0].evidenceCount, 3);
    assert.equal(results.some((candidate) => candidate.object === "carro"), false);
  });

  it("propõe poda e regeneração sem alterar neurônios ou sinapses", () => {
    const a = createNeuron({ label: "café", importance: 0.2 });
    const b = createNeuron({ label: "manhã", importance: 0.2 });
    const c = createNeuron({ label: "energia", importance: 0.2 });
    const old = new Date(Date.now() - 30 * 24 * 60 * 60 * 1000).toISOString();
    const weak = createSynapse({
      source_id: a.id, target_id: c.id, weight: 0.005,
      updated_at: old, created_at: old, uses: 0,
    });
    const neurons = [a, b, c];
    const synapses = [weak];
    const experiences = [
      { id: "e1", input: "Café de manhã.", concepts: ["café", "manhã"] },
      { id: "e2", input: "Café pela manhã.", concepts: ["café", "manhã"] },
      { id: "e3", input: "Café toda manhã.", concepts: ["café", "manhã"] },
    ];
    const beforeWeight = weak.weight;
    const preview = previewStructuralEvolution(neurons, synapses, experiences, {
      minAgeDays: 7, minCoOccurrences: 3,
    });

    assert.equal(preview.mutated, false);
    assert.equal(preview.pruneCandidates.length, 1);
    assert.deepEqual(preview.regrowthCandidates[0].concepts.sort(), ["café", "manhã"]);
    assert.equal(weak.weight, beforeWeight);
    assert.equal(synapses.length, 1);
    assert.equal(neurons.length, 3);
  });
  it("omite do grafo relações antigas sem trecho literal verificável", () => {
    const dog = createNeuron({ label: "cachorro" });
    const cat = createNeuron({ label: "gato" });
    const fur = createNeuron({ label: "pelagem" });
    const verified = createSynapse({ source_id: dog.id, target_id: fur.id });
    const legacy = createSynapse({ source_id: cat.id, target_id: fur.id });
    reinforceRelationWithEvidence(verified, {
      relation: "tem característica", experienceId: "verified", evidenceText: "Cachorro tem pelagem.", evidenceSource: "user",
    });
    reinforceRelationWithEvidence(legacy, {
      relation: "tem característica", experienceId: "legacy",
    });
    const graph = projectKnowledgeGraph(
      [dog, cat, fur], [verified, legacy],
      [{ id: "verified", input: "Cachorro tem pelagem." }]
    );
    assert.equal(graph.links.length, 1);
    assert.equal(graph.links[0].sourceId, dog.id);
  });

});

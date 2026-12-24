import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createNeuron } from "../src/core/neural-core/neuron.js";
import { createSynapse } from "../src/core/neural-core/synapse.js";
import {
  auditNetwork,
  previewSafePruning,
  scoreMaskedRecovery,
} from "../src/core/neural-core/research-council.js";

describe("Research Council: auditoria e evolução segura", () => {
  it("detecta neurônios isolados, sinapses fracas e referências inválidas", () => {
    const a = createNeuron({ label: "sol" });
    const b = createNeuron({ label: "estrela" });
    const c = createNeuron({ label: "isolado" });
    const weak = createSynapse({ source_id: a.id, target_id: b.id, weight: 0.001 });
    const dangling = createSynapse({ source_id: a.id, target_id: "missing", weight: 0.5 });
    const report = auditNetwork([a, b, c], [weak, dangling]);

    assert.deepEqual(report.isolatedNeuronIds, [c.id]);
    assert.deepEqual(report.weakSynapseIds, [weak.id]);
    assert.deepEqual(report.danglingSynapseIds, [dangling.id]);
    assert.ok(report.findings.some((f) => f.severity === "critical"));
  });

  it("mede recuperação mascarada sem modificar ativações persistentes da rede original", () => {
    const a = createNeuron({ label: "café", activation: 0.13 });
    const b = createNeuron({ label: "manhã", activation: 0.24 });
    const c = createNeuron({ label: "energia", activation: 0.35 });
    const edges = [
      createSynapse({ source_id: a.id, target_id: c.id, weight: 0.9 }),
      createSynapse({ source_id: b.id, target_id: c.id, weight: 0.9 }),
    ];
    const before = [a.activation, b.activation, c.activation];
    const result = scoreMaskedRecovery(
      [a, b, c],
      edges,
      [{ cueConcepts: ["café", "manhã"], expectedConcept: "energia" }]
    );
    assert.equal(result.tested, 1);
    assert.deepEqual([a.activation, b.activation, c.activation], before);
  });

  it("simula poda em cópia e nunca altera as sinapses originais", () => {
    const a = createNeuron({ label: "a" });
    const b = createNeuron({ label: "b" });
    const weak = createSynapse({ source_id: a.id, target_id: b.id, weight: 0.001, uses: 0 });
    const beforeWeight = weak.weight;
    const preview = previewSafePruning(
      [a, b],
      [weak],
      [{ cueConcepts: ["a"], expectedConcept: "b" }]
    );
    assert.deepEqual(preview.candidateSynapseIds, [weak.id]);
    assert.equal(weak.weight, beforeWeight);
    assert.ok(preview.warning.includes("não altera"));
  });

  it("não aprova evolução sem conjunto de validação", () => {
    const a = createNeuron({ label: "a" });
    const b = createNeuron({ label: "b" });
    const weak = createSynapse({ source_id: a.id, target_id: b.id, weight: 0.001 });
    const preview = previewSafePruning([a, b], [weak], []);
    assert.equal(preview.accepted, false);
    assert.equal(preview.baseline.tested, 0);
  });
});

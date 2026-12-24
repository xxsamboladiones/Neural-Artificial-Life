import test from "node:test";
import assert from "node:assert/strict";
import { createNeuron } from "../src/core/neural-core/neuron.js";
import { createSynapse } from "../src/core/neural-core/synapse.js";
import { ensureAssociativeSynapse } from "../src/core/neural-core/dynamic-growth.js";

test("eviction removes the weakest eligible association by absolute weight", () => {
  const sourceA = createNeuron({ label: "origem forte" });
  const targetA = createNeuron({ label: "destino forte" });
  const sourceB = createNeuron({ label: "origem fraca" });
  const targetB = createNeuron({ label: "destino fraco" });
  const newSource = createNeuron({ label: "nova origem" });
  const newTarget = createNeuron({ label: "novo destino" });

  const strongNegative = createSynapse({
    source_id: sourceA.id,
    target_id: targetA.id,
    weight: -4,
    changeHistory: [{
      timestamp: new Date().toISOString(),
      weightBefore: -3.9,
      weightAfter: -4,
      delta: -0.1,
      reason: "association:candidate",
    }],
  });
  const weakPositive = createSynapse({
    source_id: sourceB.id,
    target_id: targetB.id,
    weight: 0.02,
    changeHistory: [{
      timestamp: new Date().toISOString(),
      weightBefore: 0.01,
      weightAfter: 0.02,
      delta: 0.01,
      reason: "association:candidate",
    }],
  });
  const synapses = [strongNegative, weakPositive];

  const result = ensureAssociativeSynapse(synapses, newSource, newTarget, {
    maxSynapses: 2,
    initialWeight: 0.12,
  });

  assert.equal(result.created, true);
  assert.ok(result.synapse);
  assert.ok(synapses.includes(strongNegative), "strong negative association must be preserved");
  assert.ok(!synapses.includes(weakPositive), "weak positive association must be evicted");
  assert.equal(synapses.length, 2);
});

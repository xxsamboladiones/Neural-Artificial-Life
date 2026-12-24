import test from "node:test";
import assert from "node:assert/strict";
import { OrganismBrainAdapter } from "../src/life/organism-brain-adapter.js";

test("organism brains keep learned experiences isolated", () => {
  const first = new OrganismBrainAdapter("organism-a");
  const second = new OrganismBrainAdapter("organism-b");
  first.experience("Explored Science and found discovery", ["life", "science", "discovery"]);
  assert.equal(first.summary().experiences, 1);
  assert.equal(second.summary().experiences, 0);
  assert.equal(second.summary().concepts, 0);
  assert.ok(first.recall(["life"]).length > 0, "the organism should recall an association learned from its own experience");
});

test("organism brain snapshots restore through the public NeuralBrain API", () => {
  const original = new OrganismBrainAdapter("organism-c");
  original.experience("Rested in Nature and recovered", ["life", "nature", "recovery"]);
  const restored = new OrganismBrainAdapter("organism-c", original.snapshot());
  assert.deepEqual(restored.summary(), original.summary());
  assert.deepEqual(restored.recall(["nature"], 3), original.recall(["nature"], 3));
});


test("individual brain inspection exposes its own graph and optional propagation signals", () => {
  const organism = new OrganismBrainAdapter("organism-observer");
  const empty = organism.inspect();
  assert.equal(empty.status, "available");
  assert.equal(empty.summary.concepts, 0);
  assert.equal(empty.summary.associations, 0);
  assert.deepEqual(empty.neurons, []);
  assert.deepEqual(empty.synapses, []);
  assert.deepEqual(empty.signals, []);

  organism.experience("Explored Science and discovered a new idea", ["life", "science", "discovery"]);
  const graph = organism.inspect();
  assert.equal(graph.summary.concepts, organism.summary().concepts);
  assert.equal(graph.summary.associations, organism.summary().associations);
  assert.ok(graph.neurons.length > 0);
  assert.ok(graph.neurons.every((neuron) => typeof neuron.activation === "number"));
  assert.ok(graph.synapses.every((synapse) =>
    graph.neurons.some((neuron) => neuron.id === synapse.source_id) &&
    graph.neurons.some((neuron) => neuron.id === synapse.target_id)
  ));

  const signaled = organism.inspect(["life"]);
  assert.deepEqual(signaled.cues, ["life"]);
  assert.ok(signaled.signals.length > 0, "a known cue should expose propagation attempts");
  assert.ok(signaled.signals.every((signal) =>
    typeof signal.weightedContribution === "number" &&
    typeof signal.propagated === "boolean" &&
    Array.isArray(signal.path)
  ));
});

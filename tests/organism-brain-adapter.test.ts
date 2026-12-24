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

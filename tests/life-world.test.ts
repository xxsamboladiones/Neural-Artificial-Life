import test from "node:test";
import assert from "node:assert/strict";
import { advanceWorld, createWorld, setWorldRunning } from "../src/simulation/life-world.js";

test("world starts with ten organisms and distinct validated genomes", () => {
  const world = createWorld(42);
  assert.equal(world.organisms.length, 10);
  assert.equal(new Set(world.organisms.map((organism) => JSON.stringify(organism.genome))).size, 10);
  for (const organism of world.organisms) {
    assert.equal(Object.keys(organism.genome).length, 10);
    assert.ok(Object.values(organism.genome).every((trait) => trait >= 0 && trait <= 1));
  }
});

test("life advances deterministically from its seed and accounts for actions", () => {
  const first = createWorld(7);
  const second = createWorld(7);
  for (let tick = 0; tick < 8; tick++) { advanceWorld(first); advanceWorld(second); }
  assert.equal(first.tick, 8);
  assert.deepEqual(first.organisms.map(({ energy, age, fitness }) => [energy, age, fitness]), second.organisms.map(({ energy, age, fitness }) => [energy, age, fitness]));
  assert.ok(first.events.some((event) => event.type === "explore" || event.type === "rest"));
});

test("organisms recover curiosity while resting and return to exploration", () => {
  const world = createWorld(2026);
  const organism = world.organisms[0]!;
  organism.energy = 100;
  organism.curiosity = 0;

  for (let tick = 0; tick < 30; tick++) advanceWorld(world);

  const actions = world.events
    .filter((event) => event.organismId === organism.id)
    .map((event) => event.type);
  assert.ok(actions.includes("rest"), "organism should rest to recover curiosity");
  assert.ok(actions.includes("explore"), "organism should resume exploration after recovery");
  assert.ok(organism.curiosity > 0 && organism.curiosity <= 100);
});

test("the initial population does not remain permanently in the rest action", () => {
  const world = createWorld(7);
  for (let tick = 0; tick < 30; tick++) advanceWorld(world);

  const exploredOrganisms = new Set(
    world.events.filter((event) => event.type === "explore").map((event) => event.organismId)
  );
  assert.ok(exploredOrganisms.size >= 5, "at least half of the initial population should explore");
});

test("reproduction creates descendants with inherited traits and bounded mutation", () => {
  const world = createWorld(123);
  for (const organism of world.organisms) { organism.age = 8; organism.energy = 100; organism.curiosity = 0; }
  for (let tick = 0; tick < 80 && world.organisms.length === 10; tick++) advanceWorld(world);
  const child = world.organisms.find((organism) => organism.generation > 0);
  assert.ok(child, "seeded population should reproduce in the bounded experiment");
  assert.equal(child.parentIds.length, 2);
  assert.ok(Object.values(child.genome).every((trait) => trait >= 0 && trait <= 1));
});

test("world control state can pause and resume without requiring Ollama", () => {
  const world = createWorld(9);
  setWorldRunning(world, true);
  assert.equal(world.running, true);
  setWorldRunning(world, false);
  assert.equal(world.running, false);
  assert.equal(advanceWorld(world).tick, 1);
});

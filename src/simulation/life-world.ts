export const REGIONS = ["Science", "Technology", "Nature", "Mathematics", "Unknown"] as const;
export type Region = typeof REGIONS[number];
export type LifeStatus = "alive" | "dead";
export type TraitName = "curiosity" | "exploration" | "cooperation" | "competition" | "energyEfficiency" | "riskTolerance" | "learningRate" | "memoryConsolidation" | "socialTendency" | "adaptability";
export type Genome = Record<TraitName, number>;

export interface Organism {
  id: string; name: string; speciesId: string; lineageId: string; brainReference: string; generation: number;
  parentIds: string[]; genome: Genome; energy: number; integrity: number; curiosity: number;
  stress: number; age: number; fitness: number; status: LifeStatus; region: Region;
  actions: number; createdAt: string; updatedAt: string;
}
export interface LifeEvent { id: string; tick: number; type: "birth" | "death" | "explore" | "rest" | "reproduce"; organismId: string; detail: string; at: string }
export interface LifeWorld { version: 1; seed: number; randomState: number; tick: number; running: boolean; speedMs: number; resources: Record<Region, number>; organisms: Organism[]; events: LifeEvent[]; createdAt: string; updatedAt: string }

const TRAITS: TraitName[] = ["curiosity", "exploration", "cooperation", "competition", "energyEfficiency", "riskTolerance", "learningRate", "memoryConsolidation", "socialTendency", "adaptability"];
const clamp = (n: number, min = 0, max = 1) => Math.max(min, Math.min(max, n));
const id = () => crypto.randomUUID();

export function createWorld(seed = 271828): LifeWorld {
  const world: LifeWorld = { version: 1, seed, randomState: seed >>> 0 || 1, tick: 0, running: false, speedMs: 1500,
    resources: { Science: 100, Technology: 100, Nature: 100, Mathematics: 100, Unknown: 100 }, organisms: [], events: [], createdAt: new Date().toISOString(), updatedAt: new Date().toISOString() };
  for (let i = 0; i < 10; i++) {
    const genome = Object.fromEntries(TRAITS.map((trait) => [trait, random(world) * 0.7 + 0.15])) as Genome;
    const organism = makeOrganism(world, genome, `Organism ${String(i + 1).padStart(2, "0")}`, [], 0);
    world.organisms.push(organism);
    addEvent(world, "birth", organism, "Initial population");
  }
  return world;
}

function random(world: LifeWorld): number {
  let x = world.randomState >>> 0;
  x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
  world.randomState = x >>> 0;
  return world.randomState / 0x1_0000_0000;
}
function makeOrganism(world: LifeWorld, genome: Genome, name: string, parentIds: string[], generation: number): Organism {
  const now = new Date().toISOString();
  const organismId = id();
  return { id: organismId, name, speciesId: "species-origin", lineageId: parentIds[0] ?? `lineage-${organismId.slice(0, 8)}`, brainReference: `organism-brain:${organismId}`, generation, parentIds, genome,
    energy: 70 + random(world) * 30, integrity: 100, curiosity: genome.curiosity * 100, stress: 0, age: 0, fitness: 0, status: "alive",
    region: REGIONS[Math.floor(random(world) * REGIONS.length)]!, actions: 0, createdAt: now, updatedAt: now };
}
function addEvent(world: LifeWorld, type: LifeEvent["type"], organism: Organism, detail: string) {
  world.events.unshift({ id: id(), tick: world.tick, type, organismId: organism.id, detail, at: new Date().toISOString() });
  world.events.length = Math.min(world.events.length, 300);
}

export function advanceWorld(world: LifeWorld): LifeWorld {
  world.tick++;
  for (const organism of world.organisms) {
    if (organism.status !== "alive") continue;
    organism.age++; organism.actions++;
    // Curiosity is renewable: without recovery during rest, organisms with low
    // initial traits can become permanently trapped in the rest action.
    const explorationDrive = organism.curiosity * 0.7 + organism.genome.exploration * 30;
    const need = organism.energy < 38 || explorationDrive <= 35 ? "rest" : "explore";
    if (need === "rest") {
      organism.energy = Math.min(100, organism.energy + 15 * (0.7 + organism.genome.energyEfficiency * 0.6));
      organism.curiosity = Math.min(100, organism.curiosity + 8 + organism.genome.adaptability * 2);
      organism.stress = Math.max(0, organism.stress - 8);
      addEvent(world, "rest", organism, "Recovered energy and curiosity");
    } else {
      const cost = 7 * (1.25 - organism.genome.energyEfficiency * 0.5);
      organism.energy -= cost;
      const resource = world.resources[organism.region];
      const gain = (4 + organism.genome.adaptability * 5) * (resource > 0 ? 1 : 0.2);
      organism.curiosity = Math.max(0, organism.curiosity - 12);
      organism.fitness += gain * 0.1;
      world.resources[organism.region] = Math.max(0, resource - 0.4);
      addEvent(world, "explore", organism, `${organism.region}: +${gain.toFixed(1)} adaptation; ${cost.toFixed(1)} energy`);
    }
    organism.energy = clamp(organism.energy, 0, 100);
    if (organism.energy <= 0) organism.integrity -= 20;
    else organism.integrity = Math.min(100, organism.integrity + 0.5);
    organism.updatedAt = new Date().toISOString();
    if (organism.integrity <= 0) { organism.status = "dead"; addEvent(world, "death", organism, "Integrity depleted"); }
  }
  reproduceEligible(world);
  for (const region of REGIONS) world.resources[region] = Math.min(100, world.resources[region] + 0.15);
  world.updatedAt = new Date().toISOString();
  return world;
}

function reproduceEligible(world: LifeWorld) {
  const alive = world.organisms.filter((item) => item.status === "alive");
  if (alive.length >= 100) return;
  for (const parent of alive) {
    if (parent.energy < 85 || parent.age < 4 || random(world) > 0.12) continue;
    const mate = alive.find((candidate) => candidate.id !== parent.id && candidate.region === parent.region && candidate.energy >= 70 && candidate.age >= 4);
    if (!mate || world.organisms.length >= 100) continue;
    const genome = Object.fromEntries(TRAITS.map((trait) => {
      const inherited = (parent.genome[trait] + mate.genome[trait]) / 2;
      const mutated = random(world) < 0.08 ? inherited + (random(world) - 0.5) * 0.2 : inherited;
      return [trait, clamp(mutated)];
    })) as Genome;
    parent.energy -= 30; mate.energy -= 20;
    const child = makeOrganism(world, genome, `Generation ${Math.max(parent.generation, mate.generation) + 1}`, [parent.id, mate.id], Math.max(parent.generation, mate.generation) + 1);
    child.lineageId = parent.lineageId;
    child.speciesId = genomeDistance(parent.genome, mate.genome) > 0.3 ? `species-${child.id.slice(0, 8)}` : parent.speciesId;
    world.organisms.push(child); addEvent(world, "birth", child, `Parents ${parent.name} and ${mate.name}; mutation rate 8%`);
    addEvent(world, "reproduce", parent, `Offspring ${child.name}`);
    if (world.organisms.length >= 100) break;
  }
}
function genomeDistance(a: Genome, b: Genome) { return TRAITS.reduce((sum, trait) => sum + Math.abs(a[trait] - b[trait]), 0) / TRAITS.length; }

export function setWorldRunning(world: LifeWorld, running: boolean): LifeWorld { world.running = running; world.updatedAt = new Date().toISOString(); return world; }
export function setWorldSpeed(world: LifeWorld, speedMs: number): LifeWorld { world.speedMs = Math.max(250, Math.min(60_000, Math.round(speedMs))); world.updatedAt = new Date().toISOString(); return world; }

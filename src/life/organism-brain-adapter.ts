import { NeuralBrain } from "../core/brain.js";
import type { BrainState } from "../core/neural-core/index.js";

export interface OrganismBrainSummary {
  organismId: string;
  experiences: number;
  concepts: number;
  associations: number;
}

/** Owns one isolated NeuralBrain instance and exposes only supported cognitive operations. */
export class OrganismBrainAdapter {
  readonly organismId: string;
  private readonly brain: NeuralBrain;

  constructor(organismId: string, initialState?: Partial<BrainState>) {
    this.organismId = organismId;
    this.brain = new NeuralBrain(initialState);
  }

  experience(input: string, concepts: string[]) {
    const result = this.brain.learn(input.slice(0, 400), concepts.slice(0, 8));
    return { acceptedConcepts: result.concepts, growth: result.associativeGrowth };
  }

  recall(cues: string[], topK = 5) {
    return this.brain.predictAssociations(cues.slice(0, 8), Math.max(1, Math.min(10, topK)));
  }

  summary(): OrganismBrainSummary {
    const state = this.brain.state;
    return { organismId: this.organismId, experiences: state.experiences.length, concepts: state.neurons.length, associations: state.synapses.length };
  }

  snapshot(): BrainState {
    return structuredClone(this.brain.state);
  }
}

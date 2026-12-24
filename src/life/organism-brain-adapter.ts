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

  /** Read-only projection for the individual Brain Observatory. Signals are computed only on explicit cues. */
  inspect(cues: string[] = []) {
    const normalizedCues = cues.slice(0, 8).map((cue) => cue.trim().slice(0, 64)).filter(Boolean);
    const propagation = normalizedCues.length
      ? this.brain.activateWithSignals(normalizedCues, 3)
      : { activated: [], signals: [], traces: [] };
    const state = this.brain.state;
    const neurons = state.neurons.slice(0, 500).map((neuron) => ({
      id: neuron.id,
      label: neuron.label,
      kind: neuron.kind,
      layer: neuron.layer,
      bias: neuron.bias,
      z: neuron.z,
      activation: neuron.activation,
      importance: neuron.importance,
      last_active: neuron.last_active,
      activationHistory: (neuron.activationHistory ?? []).slice(0, 8),
      learningHistory: (neuron.learningHistory ?? []).slice(0, 5),
    }));
    const includedNeuronIds = new Set(neurons.map((neuron) => neuron.id));
    const synapses = state.synapses
      .filter((synapse) => includedNeuronIds.has(synapse.source_id) && includedNeuronIds.has(synapse.target_id))
      .slice(0, 1500)
      .map((synapse) => ({
        id: synapse.id,
        source_id: synapse.source_id,
        target_id: synapse.target_id,
        weight: synapse.weight,
        gradient: synapse.gradient,
        uses: synapse.uses,
        created_at: synapse.created_at,
        updated_at: synapse.updated_at,
        changeHistory: (synapse.changeHistory ?? []).slice(0, 6),
      }));
    return {
      status: "available" as const,
      summary: this.summary(),
      neurons,
      synapses,
      signals: propagation.signals,
      traces: propagation.traces,
      activatedNeuronIds: propagation.activated.map((neuron) => neuron.id),
      cues: normalizedCues,
      truncated: state.neurons.length > neurons.length || state.synapses.length > synapses.length,
    };
  }

  summary(): OrganismBrainSummary {
    const state = this.brain.state;
    return { organismId: this.organismId, experiences: state.experiences.length, concepts: state.neurons.length, associations: state.synapses.length };
  }

  snapshot(): BrainState {
    return structuredClone(this.brain.state);
  }
}

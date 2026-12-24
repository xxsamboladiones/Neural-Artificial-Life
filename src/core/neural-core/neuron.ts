import { randomUUID } from "node:crypto";
import { safeNumber, type ActivationType } from "./activation.js";

export type NeuronKind = "concept" | "input" | "hidden" | "output" | "system";

export interface ActivationHistoryEntry {
  timestamp: string;
  z: number;
  activation: number;
}

export interface NeuronLearningEntry {
  timestamp: string;
  biasBefore: number;
  biasAfter: number;
  gradient: number;
  reason: string;
}

export interface Neuron {
  id: string;
  label: string;
  kind: NeuronKind;
  layer: number;
  bias: number;
  z: number;
  activation: number;
  activationFn: ActivationType;
  gradient: number;
  importance: number;
  activationHistory: ActivationHistoryEntry[];
  learningHistory: NeuronLearningEntry[];
  created_at: string;
  last_active: string;
}

export interface CreateNeuronOptions {
  id?: string;
  label: string;
  kind?: NeuronKind;
  layer?: number;
  bias?: number;
  z?: number;
  activation?: number;
  activationFn?: ActivationType;
  gradient?: number;
  importance?: number;
  activationHistory?: ActivationHistoryEntry[];
  learningHistory?: NeuronLearningEntry[];
  created_at?: string;
  last_active?: string;
}

const MAX_ACTIVATION_HISTORY = 40;
const MAX_LEARNING_HISTORY = 40;

export function createNeuron(options: CreateNeuronOptions): Neuron {
  const now = new Date().toISOString();
  return {
    id: options.id ?? randomUUID(),
    label: options.label.trim().slice(0, 64),
    kind: options.kind ?? "concept",
    layer: options.layer ?? 0,
    bias: safeNumber(options.bias ?? 0, 0),
    z: safeNumber(options.z ?? 0, 0),
    activation: safeNumber(options.activation ?? 0, 0),
    activationFn: options.activationFn ?? "sigmoid",
    gradient: safeNumber(options.gradient ?? 0, 0),
    importance: safeNumber(options.importance ?? 0.5, 0.5),
    activationHistory: options.activationHistory ?? [],
    learningHistory: options.learningHistory ?? [],
    created_at: options.created_at ?? now,
    last_active: options.last_active ?? now,
  };
}

export function recordNeuronActivation(
  neuron: Neuron,
  z: number,
  activation: number,
  maxHistory = MAX_ACTIVATION_HISTORY
): void {
  const timestamp = new Date().toISOString();
  neuron.z = safeNumber(z, 0);
  neuron.activation = safeNumber(activation, 0);
  neuron.last_active = timestamp;
  neuron.activationHistory.unshift({
    timestamp,
    z: neuron.z,
    activation: neuron.activation,
  });
  if (neuron.activationHistory.length > maxHistory) {
    neuron.activationHistory.length = maxHistory;
  }
}

export function recordNeuronLearning(
  neuron: Neuron,
  biasBefore: number,
  biasAfter: number,
  gradient: number,
  reason: string,
  maxHistory = MAX_LEARNING_HISTORY
): void {
  const timestamp = new Date().toISOString();
  neuron.learningHistory.unshift({
    timestamp,
    biasBefore: safeNumber(biasBefore, 0),
    biasAfter: safeNumber(biasAfter, 0),
    gradient: safeNumber(gradient, 0),
    reason,
  });
  if (neuron.learningHistory.length > maxHistory) {
    neuron.learningHistory.length = maxHistory;
  }
}

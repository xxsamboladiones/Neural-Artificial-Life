import { applyActivation, safeNumber } from "./activation.js";
import { recordNeuronActivation, type Neuron } from "./neuron.js";
import type { Synapse } from "./synapse.js";

export interface PropagationSignal {
  from: string;
  to: string;
  weight: number;
  sourceActivation: number;
  weightedContribution: number;
  z: number;
  baselineActivation: number;
  activation: number;
  activationDelta: number;
  propagated: boolean;
  stopReason:
    | "propagated"
    | "insufficient_weighted_contribution"
    | "insufficient_activation_delta";
  /** Caminho de IDs desde a semente até a aresta observada. */
  path: string[];
  /** Produto assinado dos pesos ao longo do caminho; diagnóstico, não probabilidade. */
  pathWeightProduct: number;
  step: number;
}

export interface PropagationTracePath {
  neuronIds: string[];
  labels: string[];
  pathWeightProduct: number;
}

export interface PropagationTrace {
  neuronId: string;
  label: string;
  activation: number;
  isSeed: boolean;
  paths: PropagationTracePath[];
}

export interface PropagationThresholds {
  /** Diferença mínima entre a ativação real e a ativação causada apenas pelo bias. */
  minActivationDelta: number;
  /** Soma mínima de contribuições ponderadas positivas para permitir propagação. */
  minWeightedContribution: number;
}

export const DEFAULT_PROPAGATION_THRESHOLDS: Readonly<PropagationThresholds> = {
  minActivationDelta: 0.005,
  minWeightedContribution: 0.001,
};

/**
 * Soma ponderada: z = Σ(wᵢ × xᵢ) + b
 */
export function computeWeightedSum(
  inputs: number[],
  weights: number[],
  bias: number
): number {
  const len = Math.min(inputs.length, weights.length);
  let sum = safeNumber(bias, 0);
  for (let i = 0; i < len; i++) {
    sum += safeNumber(weights[i], 0) * safeNumber(inputs[i], 0);
  }
  return safeNumber(sum, 0);
}

/**
 * Calcula z e a ativação de um único neurônio a partir de suas sinapses de entrada.
 */
export function forwardNeuron(
  neuron: Neuron,
  incomingSynapses: Synapse[],
  neuronById: Map<string, Neuron>,
  recordHistory = false
): { z: number; activation: number } {
  let z = safeNumber(neuron.bias, 0);
  for (const syn of incomingSynapses) {
    const source = neuronById.get(syn.source_id);
    if (!source) continue;
    z += safeNumber(syn.weight, 0) * safeNumber(source.activation, 0);
  }
  z = safeNumber(z, 0);
  const activation = applyActivation(neuron.activationFn, z);

  if (recordHistory) {
    recordNeuronActivation(neuron, z, activation);
  } else {
    neuron.z = z;
    neuron.activation = activation;
    neuron.last_active = new Date().toISOString();
  }

  return { z, activation };
}

/**
 * Ordenação topológica (algoritmo de Kahn) para redes acíclicas direcionadas (DAGs).
 * Caso haja ciclos, retorna hasCycle = true e inclui os nós restantes ao final.
 */
export function topologicalSort(
  neurons: Neuron[],
  synapses: Synapse[]
): { order: Neuron[]; hasCycle: boolean } {
  const neuronById = new Map(neurons.map((n) => [n.id, n]));
  const inDegree = new Map<string, number>();
  const outgoing = new Map<string, string[]>();

  for (const n of neurons) {
    inDegree.set(n.id, 0);
    outgoing.set(n.id, []);
  }

  for (const s of synapses) {
    if (!neuronById.has(s.source_id) || !neuronById.has(s.target_id)) continue;
    inDegree.set(s.target_id, (inDegree.get(s.target_id) ?? 0) + 1);
    outgoing.get(s.source_id)!.push(s.target_id);
  }

  const queue: Neuron[] = [];
  for (const n of neurons) {
    if ((inDegree.get(n.id) ?? 0) === 0) {
      queue.push(n);
    }
  }
  queue.sort((a, b) => a.layer - b.layer);

  const order: Neuron[] = [];
  const visited = new Set<string>();

  while (queue.length > 0) {
    const current = queue.shift()!;
    order.push(current);
    visited.add(current.id);

    for (const targetId of outgoing.get(current.id) ?? []) {
      const nextDeg = (inDegree.get(targetId) ?? 0) - 1;
      inDegree.set(targetId, nextDeg);
      if (nextDeg === 0) {
        const target = neuronById.get(targetId);
        if (target) queue.push(target);
      }
    }
  }

  const hasCycle = order.length < neurons.length;
  if (hasCycle) {
    for (const n of neurons) {
      if (!visited.has(n.id)) order.push(n);
    }
  }

  return { order, hasCycle };
}

/**
 * Propagação direta (forward pass) em um grafo direcionado acíclico.
 * Neurônios presentes em inputValues recebem os valores de entrada diretamente.
 */
export function forwardDAG(
  neurons: Neuron[],
  synapses: Synapse[],
  inputValues: Map<string, number>,
  recordHistory = false
): {
  order: Neuron[];
  hasCycle: boolean;
  outputs: Map<string, { z: number; activation: number }>;
} {
  const neuronById = new Map(neurons.map((n) => [n.id, n]));
  const incomingByTarget = new Map<string, Synapse[]>();

  for (const n of neurons) {
    incomingByTarget.set(n.id, []);
  }
  for (const s of synapses) {
    if (incomingByTarget.has(s.target_id)) {
      incomingByTarget.get(s.target_id)!.push(s);
    }
  }

  const { order, hasCycle } = topologicalSort(neurons, synapses);
  const outputs = new Map<string, { z: number; activation: number }>();

  for (const neuron of order) {
    if (inputValues.has(neuron.id)) {
      const val = safeNumber(inputValues.get(neuron.id)!, 0);
      if (recordHistory) {
        recordNeuronActivation(neuron, val, val);
      } else {
        neuron.z = val;
        neuron.activation = val;
        neuron.last_active = new Date().toISOString();
      }
      outputs.set(neuron.id, { z: val, activation: val });
      continue;
    }

    const incoming = incomingByTarget.get(neuron.id) ?? [];
    if (incoming.length === 0 && neuron.kind === "input") {
      outputs.set(neuron.id, { z: neuron.z, activation: neuron.activation });
      continue;
    }

    const res = forwardNeuron(neuron, incoming, neuronById, recordHistory);
    outputs.set(neuron.id, res);
  }

  return { order, hasCycle, outputs };
}

/**
 * Propagação associativa em grafo com ciclos e profundidade limitada.
 *
 * A função de ativação pode ter um valor diferente de zero mesmo sem entradas
 * (por exemplo, sigmoid(0) = 0.5). Por isso, a propagação é decidida pela
 * diferença em relação à ativação de referência causada apenas pelo bias,
 * e não pelo valor bruto da ativação.
 */
export function spreadActivation(
  neurons: Neuron[],
  synapses: Synapse[],
  seedIds: string[],
  depth = 2,
  explicitRelationsOnly = false,
  thresholds: Partial<PropagationThresholds> = {}
): { activated: Neuron[]; signals: PropagationSignal[]; traces: PropagationTrace[] } {
  const minActivationDelta = Math.max(
    0,
    safeNumber(
      thresholds.minActivationDelta ?? DEFAULT_PROPAGATION_THRESHOLDS.minActivationDelta,
      DEFAULT_PROPAGATION_THRESHOLDS.minActivationDelta
    )
  );
  const minWeightedContribution = Math.max(
    0,
    safeNumber(
      thresholds.minWeightedContribution ?? DEFAULT_PROPAGATION_THRESHOLDS.minWeightedContribution,
      DEFAULT_PROPAGATION_THRESHOLDS.minWeightedContribution
    )
  );
  const neuronById = new Map(neurons.map((n) => [n.id, n]));
  const outgoingBySource = new Map<string, Synapse[]>();
  const incomingByTarget = new Map<string, Synapse[]>();

  for (const neuron of neurons) {
    neuron.z = 0;
    neuron.activation = 0;
    outgoingBySource.set(neuron.id, []);
    incomingByTarget.set(neuron.id, []);
  }

  const usableSynapses = explicitRelationsOnly
    ? synapses.filter((synapse) =>
        synapse.changeHistory.some((entry) => entry.reason.startsWith("explicit_relation:"))
      )
    : synapses;

  for (const synapse of usableSynapses) {
    if (outgoingBySource.has(synapse.source_id) && neuronById.has(synapse.target_id)) {
      outgoingBySource.get(synapse.source_id)!.push(synapse);
      incomingByTarget.get(synapse.target_id)!.push(synapse);
    }
  }

  const seedSet = new Set(seedIds);
  const reachedSet = new Set<string>();
  let frontier = new Set<string>();

  for (const id of seedSet) {
    const neuron = neuronById.get(id);
    if (!neuron) continue;
    recordNeuronActivation(neuron, 1, 1);
    reachedSet.add(neuron.id);
    frontier.add(neuron.id);
  }

  const signals: PropagationSignal[] = [];
  const pathsByNeuron = new Map<string, Array<{ neuronIds: string[]; weightProduct: number }>>();
  for (const id of frontier) {
    pathsByNeuron.set(id, [{ neuronIds: [id], weightProduct: 1 }]);
  }
  const maxPathsPerNeuron = 5;

  for (let step = 1; step <= Math.max(0, Math.floor(depth)); step++) {
    const candidateTargets = new Set<string>();
    for (const sourceId of frontier) {
      for (const edge of outgoingBySource.get(sourceId) ?? []) {
        if (!seedSet.has(edge.target_id)) {
          candidateTargets.add(edge.target_id);
        }
      }
    }

    if (candidateTargets.size === 0) break;

    const nextFrontier = new Set<string>();

    for (const targetId of candidateTargets) {
      const target = neuronById.get(targetId);
      if (!target) continue;

      const baselineActivation = applyActivation(target.activationFn, safeNumber(target.bias, 0));
      const contributions: Array<{
        synapse: Synapse;
        source: Neuron;
        weightedContribution: number;
      }> = [];

      let weightedInput = 0;
      for (const synapse of incomingByTarget.get(targetId) ?? []) {
        if (!reachedSet.has(synapse.source_id)) continue;
        const source = neuronById.get(synapse.source_id);
        if (!source) continue;

        const weightedContribution = safeNumber(
          safeNumber(synapse.weight, 0) * safeNumber(source.activation, 0),
          0
        );
        weightedInput = safeNumber(weightedInput + weightedContribution, weightedInput);
        contributions.push({ synapse, source, weightedContribution });
      }

      const z = safeNumber(target.bias, 0) + safeNumber(weightedInput, 0);
      const activation = safeNumber(applyActivation(target.activationFn, z), 0);
      const activationDelta = safeNumber(activation - baselineActivation, 0);
      const hasEnoughWeightedContribution = weightedInput > minWeightedContribution;
      const hasEnoughActivationDelta = activationDelta > minActivationDelta;
      const hasPositiveSignal = hasEnoughWeightedContribution && hasEnoughActivationDelta;
      const stopReason = !hasEnoughWeightedContribution
        ? "insufficient_weighted_contribution"
        : !hasEnoughActivationDelta
          ? "insufficient_activation_delta"
          : "propagated";

      // Registra também tentativas bloqueadas: isso permite explicar por que
      // uma aresta não conseguiu ativar o neurônio de destino.
      for (const contribution of contributions) {
        const sourcePaths = pathsByNeuron.get(contribution.source.id) ?? [
          { neuronIds: [contribution.source.id], weightProduct: 1 },
        ];
        for (const sourcePath of sourcePaths) {
          if (sourcePath.neuronIds.includes(target.id)) continue;
          const weight = safeNumber(contribution.synapse.weight, 0);
          signals.push({
            from: contribution.source.id,
            to: target.id,
            weight,
            sourceActivation: safeNumber(contribution.source.activation, 0),
            weightedContribution: contribution.weightedContribution,
            z,
            baselineActivation,
            activation,
            activationDelta,
            propagated: hasPositiveSignal,
            stopReason,
            path: [...sourcePath.neuronIds, target.id],
            pathWeightProduct: safeNumber(sourcePath.weightProduct * weight, 0),
            step,
          });
        }
      }

      if (!hasPositiveSignal) continue;

      // Guarda rotas que efetivamente contribuíram positivamente para o alvo.
      // O produto dos pesos serve apenas para ordenar trilhas candidatas; não é
      // interpretado como probabilidade nem substitui a ativação não linear.
      const candidatePaths = contributions
        .filter((item) => item.weightedContribution > 0)
        .flatMap((item) => {
          const sourcePaths = pathsByNeuron.get(item.source.id) ?? [
            { neuronIds: [item.source.id], weightProduct: 1 },
          ];
          return sourcePaths
            .filter((path) => !path.neuronIds.includes(target.id))
            .map((path) => ({
              neuronIds: [...path.neuronIds, target.id],
              weightProduct: safeNumber(
                path.weightProduct * safeNumber(item.synapse.weight, 0),
                0
              ),
            }));
        });
      const existingPaths = pathsByNeuron.get(target.id) ?? [];
      const existingPathKeys = new Set(existingPaths.map((path) => path.neuronIds.join("::")));
      const uniquePaths = new Map<string, { neuronIds: string[]; weightProduct: number }>();
      for (const path of [...existingPaths, ...candidatePaths]) {
        uniquePaths.set(path.neuronIds.join("::"), path);
      }
      const retainedPaths = [...uniquePaths.values()]
        .sort((a, b) => Math.abs(b.weightProduct) - Math.abs(a.weightProduct))
        .slice(0, maxPathsPerNeuron);
      const addedNewPath = retainedPaths.some(
        (path) => !existingPathKeys.has(path.neuronIds.join("::"))
      );
      pathsByNeuron.set(target.id, retainedPaths);

      const previousActivation = target.activation;
      if (activation > previousActivation) {
        recordNeuronActivation(target, z, activation);
      }

      reachedSet.add(target.id);

      if (activation > previousActivation + 1e-9 || addedNewPath) {
        nextFrontier.add(target.id);
      }
    }

    frontier = nextFrontier;
    if (frontier.size === 0) break;
  }

  const activated = neurons
    .filter((neuron) => reachedSet.has(neuron.id))
    .sort((a, b) => b.activation - a.activation);
  const traces: PropagationTrace[] = activated.map((neuron) => ({
    neuronId: neuron.id,
    label: neuron.label,
    activation: neuron.activation,
    isSeed: seedSet.has(neuron.id),
    paths: (pathsByNeuron.get(neuron.id) ?? [])
      .map((path) => ({
        neuronIds: path.neuronIds,
        labels: path.neuronIds.map((id) => neuronById.get(id)?.label ?? id),
        pathWeightProduct: path.weightProduct,
      })),
  }));

  return { activated, signals, traces };
}

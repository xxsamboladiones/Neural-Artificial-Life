import {
  applyActivationDerivative,
  clamp,
  isTrainableActivation,
  safeNumber,
} from "./activation.js";
import { computeLoss, computeLossGradient, type LossType } from "./loss.js";
import type { Neuron } from "./neuron.js";
import { forwardDAG } from "./propagation.js";
import type { Synapse } from "./synapse.js";

export interface BackpropOptions {
  lossFn?: LossType;
  gradientClip?: number;
  recordHistory?: boolean;
}

export interface BackpropResult {
  loss: number;
  predictions: number[];
  neuronGradients: Map<string, number>;
  synapseGradients: Map<string, number>;
  biasGradients: Map<string, number>;
  maxGradientMagnitude: number;
  minNonZeroGradientMagnitude: number;
  clipped: boolean;
  vanishingWarning: boolean;
}

/**
 * Executa uma passagem completa de forward + backpropagation em uma rede
 * com múltiplas conexões e neurônios, respeitando a topologia do grafo e a regra da cadeia.
 *
 * Equações:
 *   L = 1/2 * (ŷ - y)²  (para MSE)
 *   ∂L/∂ŷ = ŷ - y
 *   δⱼ = ∂L/∂zⱼ = (∂L/∂aⱼ) × σ'(zⱼ)
 *   ∂L/∂wᵢⱼ = δⱼ × aᵢ
 *   ∂L/∂bⱼ = δⱼ
 */
export function backpropagateSample(
  neurons: Neuron[],
  synapses: Synapse[],
  inputValues: Map<string, number>,
  outputIds: string[],
  targets: number[],
  options: BackpropOptions = {}
): BackpropResult {
  const lossFn = options.lossFn ?? "mse";
  const gradientClip = options.gradientClip ?? 5.0;
  const recordHistory = options.recordHistory ?? false;

  if (outputIds.length !== targets.length || outputIds.length === 0) {
    throw new Error("outputIds e targets devem ter o mesmo tamanho não nulo.");
  }

  const neuronById = new Map(neurons.map((n) => [n.id, n]));
  for (const n of neurons) {
    if (!inputValues.has(n.id) && !isTrainableActivation(n.activationFn)) {
      throw new Error(
        `Neurônio "${n.label}" usa função degrau, que possui derivada nula e não deve ser usada no treinamento por gradiente.`
      );
    }
  }

  const { order } = forwardDAG(neurons, synapses, inputValues, recordHistory);

  const predictions = outputIds.map((id) => {
    const n = neuronById.get(id);
    if (!n) throw new Error(`Neurônio de saída não encontrado: ${id}`);
    return safeNumber(n.activation, 0);
  });

  const loss = computeLoss(predictions, targets, lossFn);
  const lossGrads = computeLossGradient(predictions, targets, lossFn);

  const outgoingBySource = new Map<string, Synapse[]>();
  const incomingByTarget = new Map<string, Synapse[]>();
  for (const n of neurons) {
    outgoingBySource.set(n.id, []);
    incomingByTarget.set(n.id, []);
  }
  for (const s of synapses) {
    outgoingBySource.get(s.source_id)?.push(s);
    incomingByTarget.get(s.target_id)?.push(s);
  }

  const outputIndexMap = new Map<string, number>();
  outputIds.forEach((id, idx) => outputIndexMap.set(id, idx));

  const neuronGradients = new Map<string, number>();
  const biasGradients = new Map<string, number>();
  const synapseGradients = new Map<string, number>();

  let maxGrad = 0;
  let minNonZeroGrad = Infinity;
  let clipped = false;

  const clipValue = (g: number): number => {
    const safe = safeNumber(g, 0);
    if (gradientClip > 0 && Math.abs(safe) > gradientClip) {
      clipped = true;
      return clamp(safe, -gradientClip, gradientClip);
    }
    return safe;
  };

  // Percorre em ordem topológica reversa (saída -> camadas ocultas -> entrada)
  for (let i = order.length - 1; i >= 0; i--) {
    const neuron = order[i];
    if (inputValues.has(neuron.id)) {
      neuron.gradient = 0;
      neuronGradients.set(neuron.id, 0);
      continue;
    }

    let dL_da = 0;
    const outIdx = outputIndexMap.get(neuron.id);
    const outgoing = outgoingBySource.get(neuron.id) ?? [];

    // Simplificação analítica exata e numericamente estável para Sigmoid + BCE na saída:
    // δ = (ŷ - y) / N, evitando divisão por p*(1-p) próximo de 0 ou 1.
    if (
      lossFn === "bce" &&
      outIdx !== undefined &&
      neuron.activationFn === "sigmoid" &&
      outgoing.length === 0
    ) {
      const directDelta = clipValue(
        (safeNumber(predictions[outIdx], 0) - safeNumber(targets[outIdx], 0)) /
          outputIds.length
      );
      neuron.gradient = directDelta;
      neuronGradients.set(neuron.id, directDelta);
      biasGradients.set(neuron.id, directDelta);

      const absDelta = Math.abs(directDelta);
      if (absDelta > maxGrad) maxGrad = absDelta;
      if (absDelta > 0 && absDelta < minNonZeroGrad) minNonZeroGrad = absDelta;

      for (const inSyn of incomingByTarget.get(neuron.id) ?? []) {
        const source = neuronById.get(inSyn.source_id);
        const sourceActivation = source ? safeNumber(source.activation, 0) : 0;
        const dL_dw = clipValue(directDelta * sourceActivation);
        inSyn.gradient = dL_dw;
        synapseGradients.set(inSyn.id, dL_dw);
        const absW = Math.abs(dL_dw);
        if (absW > maxGrad) maxGrad = absW;
        if (absW > 0 && absW < minNonZeroGrad) minNonZeroGrad = absW;
      }
      continue;
    }

    if (outIdx !== undefined) {
      dL_da += lossGrads[outIdx];
    }

    // Soma contribuições dos neurônios de destino: Σ_k (δ_k * w_{ik})
    for (const outSyn of outgoing) {
      const targetDelta = neuronGradients.get(outSyn.target_id) ?? 0;
      dL_da += targetDelta * safeNumber(outSyn.weight, 0);
    }

    const da_dz = applyActivationDerivative(
      neuron.activationFn,
      neuron.z,
      neuron.activation
    );
    const delta = clipValue(dL_da * da_dz);

    neuron.gradient = delta;
    neuronGradients.set(neuron.id, delta);
    biasGradients.set(neuron.id, delta);

    const absDelta = Math.abs(delta);
    if (absDelta > maxGrad) maxGrad = absDelta;
    if (absDelta > 0 && absDelta < minNonZeroGrad) minNonZeroGrad = absDelta;

    // Gradiente de cada sinapse de entrada: ∂L/∂w_{ij} = δ_j * a_i
    for (const inSyn of incomingByTarget.get(neuron.id) ?? []) {
      const source = neuronById.get(inSyn.source_id);
      const sourceActivation = source ? safeNumber(source.activation, 0) : 0;
      const dL_dw = clipValue(delta * sourceActivation);
      inSyn.gradient = dL_dw;
      synapseGradients.set(inSyn.id, dL_dw);

      const absW = Math.abs(dL_dw);
      if (absW > maxGrad) maxGrad = absW;
      if (absW > 0 && absW < minNonZeroGrad) minNonZeroGrad = absW;
    }
  }

  const vanishingWarning =
    minNonZeroGrad !== Infinity && minNonZeroGrad < 1e-7 && loss > 1e-3;

  return {
    loss,
    predictions,
    neuronGradients,
    synapseGradients,
    biasGradients,
    maxGradientMagnitude: maxGrad,
    minNonZeroGradientMagnitude:
      minNonZeroGrad === Infinity ? 0 : minNonZeroGrad,
    clipped,
    vanishingWarning,
  };
}

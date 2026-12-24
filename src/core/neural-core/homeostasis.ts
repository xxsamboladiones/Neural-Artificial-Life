import { clamp, safeNumber } from "./activation.js";
import type { Neuron } from "./neuron.js";
import type { Synapse } from "./synapse.js";

export interface HomeostasisConfig {
  targetActivity: number;
  tolerance: number;
  biasAdjustRate: number;
  minBias: number;
  maxBias: number;
  maxWeight: number;
  adjustBias: boolean;
}

export const DEFAULT_HOMEOSTASIS_CONFIG: HomeostasisConfig = {
  targetActivity: 0.25,
  tolerance: 0.15,
  biasAdjustRate: 0.02,
  minBias: -2.5,
  maxBias: 2.5,
  maxWeight: 5.0,
  adjustBias: true,
};

/**
 * Homeostase neural: mantém a atividade e os parâmetros dos neurônios
 * dentro de limites operacionais estáveis ao longo do aprendizado contínuo.
 */
export function applyHomeostasis(
  neurons: Neuron[],
  synapses: Synapse[],
  partialConfig: Partial<HomeostasisConfig> = {}
): { adjustedNeurons: number; clampedSynapses: number } {
  const cfg: HomeostasisConfig = {
    ...DEFAULT_HOMEOSTASIS_CONFIG,
    ...partialConfig,
  };

  let adjustedNeurons = 0;
  let clampedSynapses = 0;

  for (const n of neurons) {
    if (!cfg.adjustBias) continue;
    if (n.kind !== "concept") continue;
    const act = safeNumber(n.activation, 0);
    const diff = act - cfg.targetActivity;

    if (Math.abs(diff) > cfg.tolerance) {
      // Se hiperativo, reduz levemente o bias; se muito silencioso após uso, ajusta suavemente
      const deltaBias =
        diff > 0
          ? -cfg.biasAdjustRate * Math.min(1, diff)
          : cfg.biasAdjustRate * 0.25;
      const nextBias = clamp(
        safeNumber(n.bias, 0) + deltaBias,
        cfg.minBias,
        cfg.maxBias
      );
      if (nextBias !== n.bias) {
        n.bias = nextBias;
        adjustedNeurons++;
      }
    }
  }

  for (const s of synapses) {
    const safeW = safeNumber(s.weight, 0);
    const clampedW = clamp(safeW, -cfg.maxWeight, cfg.maxWeight);
    if (clampedW !== s.weight) {
      s.weight = clampedW;
      clampedSynapses++;
    }
  }

  return { adjustedNeurons, clampedSynapses };
}

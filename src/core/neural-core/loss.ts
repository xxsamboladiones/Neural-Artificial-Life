import { clamp, safeNumber } from "./activation.js";

export type LossType = "mse" | "mae" | "bce";

const EPSILON = 1e-12;

/**
 * Calcula a perda para um vetor de predições ŷ e alvos y.
 *
 * Para MSE (padrão):
 *   L = (1/N) * Σ 1/2 * (ŷᵢ - yᵢ)²
 * Para N = 1: L = 1/2 * (ŷ - y)²
 */
export function computeLoss(
  predictions: number[],
  targets: number[],
  lossFn: LossType = "mse"
): number {
  if (predictions.length === 0 || predictions.length !== targets.length) {
    throw new Error("Vetores de predição e alvo devem ter o mesmo tamanho não nulo.");
  }

  const n = predictions.length;
  let total = 0;

  for (let i = 0; i < n; i++) {
    const yHat = safeNumber(predictions[i], 0);
    const y = safeNumber(targets[i], 0);

    if (lossFn === "mse") {
      const diff = yHat - y;
      total += 0.5 * diff * diff;
    } else if (lossFn === "mae") {
      total += Math.abs(yHat - y);
    } else if (lossFn === "bce") {
      const p = clamp(yHat, EPSILON, 1 - EPSILON);
      total += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    }
  }

  return safeNumber(total / n, 0);
}

/**
 * Calcula o gradiente da função de perda em relação a cada saída ∂L/∂ŷᵢ.
 *
 * Para MSE (N=1): ∂L/∂ŷ = ŷ - y
 * Para MSE (N>1): ∂L/∂ŷᵢ = (ŷᵢ - yᵢ) / N
 */
export function computeLossGradient(
  predictions: number[],
  targets: number[],
  lossFn: LossType = "mse"
): number[] {
  if (predictions.length === 0 || predictions.length !== targets.length) {
    throw new Error("Vetores de predição e alvo devem ter o mesmo tamanho não nulo.");
  }

  const n = predictions.length;
  const grads = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    const yHat = safeNumber(predictions[i], 0);
    const y = safeNumber(targets[i], 0);

    if (lossFn === "mse") {
      grads[i] = safeNumber((yHat - y) / n, 0);
    } else if (lossFn === "mae") {
      const diff = yHat - y;
      grads[i] = diff > 0 ? 1 / n : diff < 0 ? -1 / n : 0;
    } else if (lossFn === "bce") {
      const p = clamp(yHat, EPSILON, 1 - EPSILON);
      grads[i] = safeNumber((p - y) / (p * (1 - p) * n), 0);
    }
  }

  return grads;
}

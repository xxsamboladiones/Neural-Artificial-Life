/**
 * Funções de ativação matemáticas e suas derivadas para o núcleo Neural Brain.
 * Inclui proteção numérica contra NaN, Infinity e overflow exponencial.
 */

export type ActivationType =
  | "sigmoid"
  | "relu"
  | "step"
  | "bipolar_step"
  | "tanh"
  | "linear";

export const ACTIVATION_TYPES: readonly ActivationType[] = [
  "sigmoid",
  "relu",
  "step",
  "bipolar_step",
  "tanh",
  "linear",
] as const;

/**
 * Garante que um número seja finito; caso contrário retorna o valor de fallback.
 */
export function safeNumber(value: number, fallback = 0): number {
  return Number.isFinite(value) ? value : fallback;
}

/**
 * Limita um valor ao intervalo [min, max] com proteção contra NaN.
 */
export function clamp(value: number, min: number, max: number): number {
  const safe = safeNumber(value, 0);
  if (safe < min) return min;
  if (safe > max) return max;
  return safe;
}

/**
 * Sigmoide: σ(z) = 1 / (1 + e^(-z))
 * Implementação numericamente estável para evitar overflow em Math.exp.
 */
export function sigmoid(z: number): number {
  const cz = clamp(safeNumber(z, 0), -60, 60);
  if (cz >= 0) {
    return 1 / (1 + Math.exp(-cz));
  }
  const expZ = Math.exp(cz);
  return expZ / (1 + expZ);
}

/**
 * Derivada da Sigmoide: σ'(z) = σ(z) * (1 - σ(z))
 */
export function sigmoidDerivative(z: number, precomputedActivation?: number): number {
  const s =
    precomputedActivation !== undefined && Number.isFinite(precomputedActivation)
      ? clamp(precomputedActivation, 0, 1)
      : sigmoid(z);
  return s * (1 - s);
}

/**
 * ReLU: σ(z) = max(0, z)
 */
export function relu(z: number): number {
  const safe = safeNumber(z, 0);
  return safe > 0 ? Math.min(safe, 1e6) : 0;
}

/**
 * Derivada da ReLU: σ'(z) = 1 quando z > 0, caso contrário 0.
 */
export function reluDerivative(z: number): number {
  return safeNumber(z, 0) > 0 ? 1 : 0;
}

/**
 * Degrau (Heaviside binário): f(u) = 1 quando u >= 0, caso contrário 0.
 * Disponível para experimentos e Perceptron clássico; não recomendada para backpropagation.
 */
export function step(z: number): number {
  return safeNumber(z, 0) >= 0 ? 1 : 0;
}

/**
 * Degrau bipolar: f(u) = 1 quando u >= 0, caso contrário -1.
 */
export function bipolarStep(z: number): number {
  return safeNumber(z, 0) >= 0 ? 1 : -1;
}

/**
 * Derivada da função Degrau: 0 quase em todos os pontos.
 */
export function stepDerivative(_z: number): number {
  return 0;
}

/**
 * Tangente hiperbólica: tanh(z)
 */
export function tanhActivation(z: number): number {
  return Math.tanh(clamp(safeNumber(z, 0), -30, 30));
}

/**
 * Derivada da tanh: 1 - tanh(z)^2
 */
export function tanhDerivative(z: number, precomputedActivation?: number): number {
  const a =
    precomputedActivation !== undefined && Number.isFinite(precomputedActivation)
      ? clamp(precomputedActivation, -1, 1)
      : tanhActivation(z);
  return 1 - a * a;
}

/**
 * Identidade linear: σ(z) = z
 */
export function linear(z: number): number {
  return clamp(safeNumber(z, 0), -1e6, 1e6);
}

/**
 * Derivada linear: 1
 */
export function linearDerivative(_z: number): number {
  return 1;
}

/**
 * Aplica a função de ativação escolhida ao valor de pré-ativação z.
 */
export function applyActivation(fn: ActivationType, z: number): number {
  switch (fn) {
    case "sigmoid":
      return sigmoid(z);
    case "relu":
      return relu(z);
    case "step":
      return step(z);
    case "bipolar_step":
      return bipolarStep(z);
    case "tanh":
      return tanhActivation(z);
    case "linear":
      return linear(z);
  }
}

/**
 * Calcula a derivada da função de ativação em z.
 */
export function applyActivationDerivative(
  fn: ActivationType,
  z: number,
  precomputedActivation?: number
): number {
  switch (fn) {
    case "sigmoid":
      return sigmoidDerivative(z, precomputedActivation);
    case "relu":
      return reluDerivative(z);
    case "step":
      return stepDerivative(z);
    case "bipolar_step":
      return stepDerivative(z);
    case "tanh":
      return tanhDerivative(z, precomputedActivation);
    case "linear":
      return linearDerivative(z);
  }
}

/**
 * Verifica se a função de ativação é diferenciável para treinamento por gradiente.
 */
export function isTrainableActivation(fn: ActivationType): boolean {
  return fn !== "step" && fn !== "bipolar_step";
}

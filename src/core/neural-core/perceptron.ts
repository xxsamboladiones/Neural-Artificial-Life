import { applyActivation, safeNumber, sigmoid } from "./activation.js";
import { computeLoss } from "./loss.js";

export type PerceptronActivation = "step" | "bipolar_step";

export interface PerceptronSample {
  inputs: number[];
  target: number;
}

export interface PerceptronEpochLog {
  epoch: number;
  errors: number;
  weights: number[];
  bias: number;
}

export interface PerceptronTrainOptions {
  learningRate?: number;
  maxEpochs?: number;
  maxTimeMs?: number;
  shouldStop?: () => boolean;
}

export interface PerceptronTrainResult {
  converged: boolean;
  stopReason: "zero_error" | "max_epochs" | "timeout" | "manual_stop";
  epochsRun: number;
  durationMs: number;
  finalWeights: number[];
  finalBias: number;
  history: PerceptronEpochLog[];
}

/**
 * Perceptron clássico de camada simples.
 * Referência: "Modelo matemático de um neurônio artificial perceptron de camada simples" (Bruno Carloto, 2022).
 *
 * Junção aditiva:
 *   u = Σ(wᵢ × xᵢ) + b
 * Regra de aprendizado:
 *   W(k + 1) = W(k) + η × erro × Xb(k), onde erro = y_esperado - y_previsto
 */
export class Perceptron {
  weights: number[];
  bias: number;
  activationFn: PerceptronActivation;
  learningRate: number;
  history: PerceptronEpochLog[] = [];

  constructor(
    inputSize: number,
    options: {
      weights?: number[];
      bias?: number;
      activationFn?: PerceptronActivation;
      learningRate?: number;
    } = {}
  ) {
    this.weights = options.weights
      ? options.weights.map((w) => safeNumber(w, 0))
      : new Array<number>(inputSize).fill(0);
    this.bias = safeNumber(options.bias ?? 0, 0);
    this.activationFn = options.activationFn ?? "step";
    this.learningRate = safeNumber(options.learningRate ?? 0.1, 0.1);
  }

  /**
   * Calcula u = Σ(wᵢ × xᵢ) + b
   */
  computeInducedField(inputs: number[]): number {
    if (inputs.length !== this.weights.length) {
      throw new Error(
        `Tamanho da entrada (${inputs.length}) difere do número de pesos (${this.weights.length}).`
      );
    }
    let u = this.bias;
    for (let i = 0; i < inputs.length; i++) {
      u += safeNumber(this.weights[i], 0) * safeNumber(inputs[i], 0);
    }
    return safeNumber(u, 0);
  }

  /**
   * Executa a propagação de um exemplo e retorna u e a saída prevista f(u).
   */
  predictWithDetails(inputs: number[]): { u: number; output: number } {
    const u = this.computeInducedField(inputs);
    const output = applyActivation(this.activationFn, u);
    return { u, output };
  }

  predict(inputs: number[]): number {
    return this.predictWithDetails(inputs).output;
  }

  /**
   * Treina o perceptron usando a regra W(k + 1) = W(k) + η × erro × Xb(k).
   */
  train(
    dataset: PerceptronSample[],
    options: PerceptronTrainOptions = {}
  ): PerceptronTrainResult {
    const lr = safeNumber(options.learningRate ?? this.learningRate, 0.1);
    const maxEpochs = Math.max(1, options.maxEpochs ?? 100);
    const maxTimeMs = options.maxTimeMs ?? 5000;
    const startMs = Date.now();

    this.learningRate = lr;
    this.history = [];

    let stopReason: PerceptronTrainResult["stopReason"] = "max_epochs";
    let converged = false;

    for (let epoch = 1; epoch <= maxEpochs; epoch++) {
      if (options.shouldStop?.()) {
        stopReason = "manual_stop";
        break;
      }
      if (Date.now() - startMs > maxTimeMs) {
        stopReason = "timeout";
        break;
      }

      let errors = 0;
      for (const sample of dataset) {
        const predicted = this.predict(sample.inputs);
        const error = safeNumber(sample.target, 0) - predicted;

        if (error !== 0) {
          errors++;
          for (let i = 0; i < this.weights.length; i++) {
            this.weights[i] = safeNumber(
              this.weights[i] + lr * error * safeNumber(sample.inputs[i], 0),
              this.weights[i]
            );
          }
          // Bias equivalente a entrada constante x₀ = 1
          this.bias = safeNumber(this.bias + lr * error * 1, this.bias);
        }
      }

      this.history.push({
        epoch,
        errors,
        weights: [...this.weights],
        bias: this.bias,
      });

      if (errors === 0) {
        converged = true;
        stopReason = "zero_error";
        break;
      }
    }

    return {
      converged,
      stopReason,
      epochsRun: this.history.length,
      durationMs: Date.now() - startMs,
      finalWeights: [...this.weights],
      finalBias: this.bias,
      history: this.history,
    };
  }
}

export interface SigmoidPerceptronEpochLog {
  epoch: number;
  loss: number;
  meanDw: number[];
  meanDb: number;
  weights: number[];
  bias: number;
  predictions: number[];
}

export interface SigmoidPerceptronTrainResult {
  initialWeights: number[];
  initialBias: number;
  finalWeights: number[];
  finalBias: number;
  initialLoss: number;
  finalLoss: number;
  epochsRun: number;
  converged: boolean;
  history: SigmoidPerceptronEpochLog[];
}

/**
 * Perceptron supervisionado com ativação Sigmoid, perda Binary Cross-Entropy (BCE)
 * e otimizador Gradient Descent (batch / mini-batch com média dos gradientes).
 *
 * Equações:
 *   z = Σ(xᵢ × wᵢ) + b
 *   ŷ = sigmoid(z) = 1 / (1 + e^(-z))
 *   delta = ŷ - y_esperado
 *   dwᵢ = delta × xᵢ
 *   db = delta
 *   wᵢ = wᵢ - η × mean(dwᵢ)
 *   b = b - η × mean(db)
 */
export class SigmoidPerceptron {
  weights: number[];
  bias: number;
  learningRate: number;

  constructor(
    inputSize: number,
    options: {
      weights?: number[];
      bias?: number;
      learningRate?: number;
    } = {}
  ) {
    this.weights = options.weights
      ? options.weights.map((w) => safeNumber(w, 0))
      : new Array<number>(inputSize).fill(0);
    this.bias = safeNumber(options.bias ?? 0, 0);
    this.learningRate = safeNumber(options.learningRate ?? 0.5, 0.5);
  }

  computeZ(inputs: number[]): number {
    if (inputs.length !== this.weights.length) {
      throw new Error(
        `Tamanho da entrada (${inputs.length}) difere do número de pesos (${this.weights.length}).`
      );
    }
    let z = this.bias;
    for (let i = 0; i < inputs.length; i++) {
      z += safeNumber(inputs[i], 0) * safeNumber(this.weights[i], 0);
    }
    return safeNumber(z, 0);
  }

  predictWithDetails(inputs: number[]): { z: number; probability: number; label: number } {
    const z = this.computeZ(inputs);
    const probability = sigmoid(z);
    return {
      z,
      probability,
      label: probability >= 0.5 ? 1 : 0,
    };
  }

  predict(inputs: number[]): number {
    return this.predictWithDetails(inputs).probability;
  }

  /**
   * Calcula os gradientes analíticos de um único exemplo para Sigmoid + BCE:
   *   delta = y_predito - y_esperado
   *   dwᵢ = delta × xᵢ
   *   db = delta
   */
  computeGradients(
    inputs: number[],
    target: number
  ): { prediction: number; loss: number; delta: number; dw: number[]; db: number } {
    const prediction = this.predict(inputs);
    const loss = computeLoss([prediction], [target], "bce");
    const delta = safeNumber(prediction - safeNumber(target, 0), 0);
    const dw = inputs.map((x) => safeNumber(delta * safeNumber(x, 0), 0));
    return { prediction, loss, delta, dw, db: delta };
  }

  train(
    dataset: PerceptronSample[],
    options: {
      learningRate?: number;
      epochs?: number;
      batchSize?: number;
      stopLossThreshold?: number;
    } = {}
  ): SigmoidPerceptronTrainResult {
    const lr = safeNumber(options.learningRate ?? this.learningRate, 0.5);
    const epochs = Math.max(1, options.epochs ?? 500);
    const batchSize = Math.max(1, Math.min(options.batchSize ?? dataset.length, dataset.length));
    const stopLossThreshold = options.stopLossThreshold ?? 0.02;

    this.learningRate = lr;
    const initialWeights = [...this.weights];
    const initialBias = this.bias;

    const history: SigmoidPerceptronEpochLog[] = [];
    let initialLoss = 0;
    let finalLoss = 0;
    let converged = false;

    for (let epoch = 1; epoch <= epochs; epoch++) {
      let epochLossSum = 0;
      const epochPredictions: number[] = [];
      let lastMeanDw = new Array<number>(this.weights.length).fill(0);
      let lastMeanDb = 0;

      for (let start = 0; start < dataset.length; start += batchSize) {
        const batch = dataset.slice(start, start + batchSize);
        const accDw = new Array<number>(this.weights.length).fill(0);
        let accDb = 0;

        for (const sample of batch) {
          const g = this.computeGradients(sample.inputs, sample.target);
          epochLossSum += g.loss;
          epochPredictions.push(g.prediction);
          for (let i = 0; i < this.weights.length; i++) {
            accDw[i] += g.dw[i];
          }
          accDb += g.db;
        }

        const invBatch = 1 / batch.length;
        const meanDw = accDw.map((v) => v * invBatch);
        const meanDb = accDb * invBatch;
        lastMeanDw = meanDw;
        lastMeanDb = meanDb;

        for (let i = 0; i < this.weights.length; i++) {
          this.weights[i] = safeNumber(this.weights[i] - lr * meanDw[i], this.weights[i]);
        }
        this.bias = safeNumber(this.bias - lr * meanDb, this.bias);
      }

      const epochLoss = epochLossSum / dataset.length;
      if (epoch === 1) initialLoss = epochLoss;
      finalLoss = epochLoss;

      history.push({
        epoch,
        loss: epochLoss,
        meanDw: lastMeanDw,
        meanDb: lastMeanDb,
        weights: [...this.weights],
        bias: this.bias,
        predictions: epochPredictions,
      });

      if (epochLoss <= stopLossThreshold) {
        converged = true;
        break;
      }
    }

    return {
      initialWeights,
      initialBias,
      finalWeights: [...this.weights],
      finalBias: this.bias,
      initialLoss,
      finalLoss,
      epochsRun: history.length,
      converged,
      history,
    };
  }
}

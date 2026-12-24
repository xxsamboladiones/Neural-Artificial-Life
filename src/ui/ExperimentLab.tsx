import { useState } from "react";
import { FlaskConical, Play, RotateCcw, Zap } from "lucide-react";
import { LossChart } from "./LossChart";

interface StepResult {
  weightedProducts: number[];
  weightedSum: number;
  bias: number;
  z: number;
  activation: number;
  derivative: number;
  trainable: boolean;
  loss?: number;
  dL_da?: number;
  delta?: number;
  weightGradients?: number[];
  biasGradient?: number;
  updatedWeights?: number[];
  updatedBias?: number;
}

interface SigmoidAndResult {
  initialWeights: number[];
  initialBias: number;
  finalWeights: number[];
  finalBias: number;
  initialLoss: number;
  finalLoss: number;
  epochsRun: number;
  converged: boolean;
  history: Array<{ epoch: number; loss: number }>;
  predictions: Array<{
    inputs: number[];
    target: number;
    z: number;
    probability: number;
    label: number;
  }>;
}

interface PerceptronResult {
  gate: string;
  converged: boolean;
  stopReason: string;
  epochsRun: number;
  durationMs: number;
  finalWeights: number[];
  finalBias: number;
  predictions: Array<{
    inputs: number[];
    target: number;
    u: number;
    output: number;
  }>;
}

interface XorResult {
  epochsRun: number;
  converged: boolean;
  finalLoss: number;
  history: Array<{ epoch: number; loss: number }>;
  predictions: Array<{ inputs: number[]; target: number; prediction: number }>;
}

export function ExperimentLab({ apiBase }: { apiBase: string }) {
  const [inputsText, setInputsText] = useState("2, 3");
  const [weightsText, setWeightsText] = useState("0.5, -1");
  const [bias, setBias] = useState("0.5");
  const [activationFn, setActivationFn] = useState<
    "sigmoid" | "relu" | "step" | "bipolar_step" | "tanh" | "linear"
  >("sigmoid");
  const [target, setTarget] = useState("1");
  const [learningRate, setLearningRate] = useState("0.1");
  const [lossFn, setLossFn] = useState<"mse" | "mae" | "bce">("mse");
  const [stepResult, setStepResult] = useState<StepResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const [xorResult, setXorResult] = useState<XorResult | null>(null);
  const [xorBusy, setXorBusy] = useState(false);
  const [xorLr, setXorLr] = useState("0.8");
  const [xorEpochs, setXorEpochs] = useState("1500");

  const [pGate, setPGate] = useState<"AND" | "OR">("AND");
  const [pFn, setPFn] = useState<"step" | "bipolar_step">("step");
  const [pLr, setPLr] = useState("0.2");
  const [pResult, setPResult] = useState<PerceptronResult | null>(null);
  const [pBusy, setPBusy] = useState(false);

  const [sigAndResult, setSigAndResult] = useState<SigmoidAndResult | null>(null);
  const [sigAndBusy, setSigAndBusy] = useState(false);

  const [supervisedAutoApply, setSupervisedAutoApply] = useState(true);
  const [supervisedBusy, setSupervisedBusy] = useState(false);
  const [supervisedApplying, setSupervisedApplying] = useState(false);
  const [supervisedResult, setSupervisedResult] = useState<{
    training: { epochsRun: number; converged: boolean; finalLoss: number };
    validation: { averageLoss: number; accuracy: number; predictions: number[][] };
    approved: boolean;
    autoApplied: boolean;
    candidateAvailable: boolean;
    active: boolean;
    criteria: { minAccuracy: number; maxValidationLoss: number };
  } | null>(null);
  const [supervisedRollbackAvailable, setSupervisedRollbackAvailable] = useState(false);

  async function trainSupervisedNetwork() {
    setSupervisedBusy(true);
    setError("");
    try {
      const response = await fetch(`${apiBase}/api/supervised/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ learningRate: 0.8, epochs: 3000, autoApply: supervisedAutoApply }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Falha no treinamento supervisionado.");
      setSupervisedResult(data);
      const statusResponse = await fetch(`${apiBase}/api/supervised/status`);
      if (statusResponse.ok) {
        const status = await statusResponse.json();
        setSupervisedRollbackAvailable(Boolean(status.rollbackAvailable));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro no treinamento supervisionado.");
    } finally {
      setSupervisedBusy(false);
    }
  }

  async function applySupervisedLearning() {
    setSupervisedApplying(true);
    setError("");
    try {
      const response = await fetch(`${apiBase}/api/supervised/apply`, { method: "POST" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Não foi possível aplicar o aprendizado.");
      setSupervisedResult((current) => current ? { ...current, autoApplied: false, active: true } : current);
      const statusResponse = await fetch(`${apiBase}/api/supervised/status`);
      if (statusResponse.ok) setSupervisedRollbackAvailable(Boolean((await statusResponse.json()).rollbackAvailable));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao aplicar aprendizado.");
    } finally {
      setSupervisedApplying(false);
    }
  }

  async function rollbackSupervisedLearning() {
    setSupervisedApplying(true);
    setError("");
    try {
      const response = await fetch(`${apiBase}/api/supervised/rollback`, { method: "POST" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Não foi possível restaurar a versão anterior.");
      setSupervisedResult((current) => current ? { ...current, active: true } : current);
      setSupervisedRollbackAvailable(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao restaurar aprendizado.");
    } finally {
      setSupervisedApplying(false);
    }
  }

  function parseList(text: string): number[] {
    return text
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
  }

  function loadPromptPreset() {
    setInputsText("2, 3");
    setWeightsText("0.5, -1");
    setBias("0.5");
    setActivationFn("sigmoid");
    setTarget("1");
    setLearningRate("0.1");
    setStepResult(null);
    setError("");
  }

  async function runStep(withBackprop: boolean) {
    setBusy(true);
    setError("");
    try {
      const inputs = parseList(inputsText);
      const weights = parseList(weightsText);
      if (!inputs.length || inputs.length !== weights.length) {
        throw new Error(
          "Entradas e pesos devem ser listas numéricas do mesmo tamanho."
        );
      }

      const res = await fetch(`${apiBase}/api/experiment/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          inputs,
          weights,
          bias: Number(bias),
          activationFn,
          target: withBackprop ? Number(target) : undefined,
          learningRate: Number(learningRate),
          lossFn,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Falha no experimento.");
      setStepResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao calcular.");
    } finally {
      setBusy(false);
    }
  }

  function applyUpdatedParams() {
    if (!stepResult?.updatedWeights || stepResult.updatedBias === undefined) {
      return;
    }
    setWeightsText(
      stepResult.updatedWeights.map((w) => w.toFixed(6)).join(", ")
    );
    setBias(stepResult.updatedBias.toFixed(6));
  }

  async function runSigmoidAndExperiment() {
    setSigAndBusy(true);
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/experiment/sigmoid-and`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ learningRate: 1.0, epochs: 800 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Falha no Sigmoid+BCE.");
      setSigAndResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro no Sigmoid+BCE.");
    } finally {
      setSigAndBusy(false);
    }
  }

  async function runPerceptronExperiment() {
    setPBusy(true);
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/experiment/perceptron`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gate: pGate,
          activationFn: pFn,
          learningRate: Number(pLr),
          maxEpochs: 50,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Falha no Perceptron.");
      setPResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro no Perceptron.");
    } finally {
      setPBusy(false);
    }
  }

  async function runXorExperiment() {
    setXorBusy(true);
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/experiment/xor`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          learningRate: Number(xorLr),
          epochs: Number(xorEpochs),
          hiddenSize: 4,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Falha no experimento XOR.");
      setXorResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro no XOR.");
    } finally {
      setXorBusy(false);
    }
  }

  return (
    <section className="lab-grid">
      <div className="panel" style={{ gridColumn: "1 / -1" }}>
        <div className="panel-head">
          <div>
            <span className="eyebrow">CICLO DE APRENDIZADO SUPERVISIONADO</span>
            <h2>Treinar rede neural · Aplicar aprendizado</h2>
          </div>
          <FlaskConical size={18} color="#63dcb1" />
        </div>
        <p className="muted">
          Treina uma MLP experimental para XOR, avalia em amostras holdout e só libera a aplicação quando a validação é aprovada.
          Este modelo supervisionado fica separado da memória associativa e das relações factuais do Neural Core.
        </p>
        <label className="inline-check">
          <input
            type="checkbox"
            checked={supervisedAutoApply}
            onChange={(event) => setSupervisedAutoApply(event.target.checked)}
          />
          Aplicar automaticamente quando a validação for aprovada
        </label>
        <div className="btn-row">
          <button className="btn-primary" onClick={trainSupervisedNetwork} disabled={supervisedBusy || supervisedApplying}>
            <Play size={14} /> {supervisedBusy ? "Treinando e validando..." : "Treinar rede neural"}
          </button>
          <button
            className="btn-secondary"
            onClick={applySupervisedLearning}
            disabled={supervisedApplying || supervisedBusy || !supervisedResult?.approved || supervisedResult.active}
          >
            <Zap size={14} /> {supervisedApplying ? "Aplicando..." : "Aplicar aprendizado"}
          </button>
          <button
            className="btn-secondary"
            onClick={rollbackSupervisedLearning}
            disabled={supervisedApplying || supervisedBusy || !supervisedRollbackAvailable}
          >
            <RotateCcw size={14} /> Reverter aplicação
          </button>
        </div>
        {supervisedResult && (
          <div className="xor-results">
            <div className="xor-summary">
              <span>Épocas: <strong>{supervisedResult.training.epochsRun}</strong></span>
              <span>Convergiu: <strong>{supervisedResult.training.converged ? "Sim" : "Não"}</strong></span>
              <span>Perda treino: <strong>{supervisedResult.training.finalLoss.toFixed(5)}</strong></span>
              <span>Acurácia validação: <strong>{(supervisedResult.validation.accuracy * 100).toFixed(1)}%</strong></span>
              <span>Perda validação: <strong>{supervisedResult.validation.averageLoss.toFixed(5)}</strong></span>
              <span>
                Resultado: <strong>{supervisedResult.approved ? "Aprovado" : "Reprovado"}</strong>
              </span>
              <span>
                Modelo ativo: <strong>{supervisedResult.active ? "Sim" : "Não"}</strong>
              </span>
            </div>
            <table className="xor-table">
              <thead><tr><th>Amostra</th><th>Saída esperada</th><th>Predição</th><th>Classe</th></tr></thead>
              <tbody>
                {supervisedResult.validation.predictions.map((prediction, index) => (
                  <tr key={index}>
                    <td>{["[0.05, 0.05]", "[0.05, 0.95]", "[0.95, 0.05]", "[0.95, 0.95]"][index]}</td>
                    <td>{[0, 1, 1, 0][index]}</td>
                    <td>{prediction[0].toFixed(4)}</td>
                    <td>{prediction[0] >= 0.5 ? 1 : 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <small className="muted">
              Critérios: convergência, acurácia mínima de {(supervisedResult.criteria.minAccuracy * 100).toFixed(0)}% e perda de validação máxima de {supervisedResult.criteria.maxValidationLoss}.
              {supervisedResult.autoApplied ? " Aprendizado aplicado automaticamente." : ""}
            </small>
          </div>
        )}
      </div>
      <div className="panel">
        <div className="panel-head">
          <div>
            <span className="eyebrow">LABORATÓRIO MATEMÁTICO</span>
            <h2>Neurônio, Propagação & Backpropagation</h2>
          </div>
          <button className="btn-secondary" onClick={loadPromptPreset}>
            <RotateCcw size={14} /> Exemplo Padrão (z = -1.5)
          </button>
        </div>

        {error && <div className="error">{error}</div>}

        <div className="form-grid">
          <label>
            <span>Entradas x (separadas por vírgula)</span>
            <input
              value={inputsText}
              onChange={(e) => setInputsText(e.target.value)}
            />
          </label>
          <label>
            <span>Pesos w (separados por vírgula)</span>
            <input
              value={weightsText}
              onChange={(e) => setWeightsText(e.target.value)}
            />
          </label>
          <label>
            <span>Bias (b)</span>
            <input value={bias} onChange={(e) => setBias(e.target.value)} />
          </label>
          <label>
            <span>Função de Ativação</span>
            <select
              value={activationFn}
              onChange={(e) =>
                setActivationFn(e.target.value as typeof activationFn)
              }
            >
              <option value="sigmoid">Sigmoide σ(u)</option>
              <option value="relu">ReLU max(0, u)</option>
              <option value="step">Degrau Binário (0/1)</option>
              <option value="bipolar_step">Degrau Bipolar (-1/1)</option>
              <option value="tanh">Tanh</option>
              <option value="linear">Linear</option>
            </select>
          </label>
          <label>
            <span>Alvo esperado (y)</span>
            <input value={target} onChange={(e) => setTarget(e.target.value)} />
          </label>
          <label>
            <span>Taxa de aprendizado (η)</span>
            <input
              value={learningRate}
              onChange={(e) => setLearningRate(e.target.value)}
            />
          </label>
          <label>
            <span>Função de Perda</span>
            <select
              value={lossFn}
              onChange={(e) => setLossFn(e.target.value as typeof lossFn)}
            >
              <option value="mse">MSE: ½(ŷ - y)²</option>
              <option value="mae">MAE: |ŷ - y|</option>
              <option value="bce">Binary Cross-Entropy</option>
            </select>
          </label>
        </div>

        <div className="btn-row">
          <button
            className="btn-primary"
            onClick={() => runStep(false)}
            disabled={busy}
          >
            <Play size={14} /> Executar Propagação (z e σ(z))
          </button>
          <button
            className="btn-primary"
            onClick={() => runStep(true)}
            disabled={busy}
          >
            <Zap size={14} /> Calcular Perda & Backpropagation
          </button>
          {stepResult?.updatedWeights && (
            <button className="btn-secondary" onClick={applyUpdatedParams}>
              Aplicar Novos Pesos & Bias
            </button>
          )}
        </div>

        {stepResult && (
          <div className="math-results">
            <div className="math-card wide">
              <span>1. Multiplicação (wᵢ × xᵢ) & 2. Soma Ponderada</span>
              <strong>
                [{stepResult.weightedProducts.map((p) => p.toFixed(4)).join(", ")}] → Σ ={" "}
                {stepResult.weightedSum.toFixed(4)}
              </strong>
            </div>
            <div className="math-card">
              <span>3-4. Adição do Bias (+b) → u</span>
              <strong>
                {stepResult.weightedSum.toFixed(4)} + ({stepResult.bias.toFixed(4)}) ={" "}
                {stepResult.z.toFixed(6)}
              </strong>
            </div>
            <div className="math-card">
              <span>5-6. Ativação f(u) / Saída</span>
              <strong>{stepResult.activation.toFixed(6)}</strong>
            </div>
            <div className="math-card">
              <span>Derivada f'(u)</span>
              <strong>{stepResult.derivative.toFixed(6)}</strong>
            </div>
            {stepResult.loss !== undefined && (
              <>
                <div className="math-card">
                  <span>Perda (L)</span>
                  <strong>{stepResult.loss.toFixed(6)}</strong>
                </div>
                <div className="math-card">
                  <span>∂L/∂ŷ</span>
                  <strong>{stepResult.dL_da?.toFixed(6)}</strong>
                </div>
                <div className="math-card">
                  <span>δ = ∂L/∂b</span>
                  <strong>{stepResult.delta?.toFixed(6)}</strong>
                </div>
                <div className="math-card wide">
                  <span>Gradientes dos Pesos (∂L/∂w)</span>
                  <strong>
                    [{stepResult.weightGradients?.map((g) => g.toFixed(6)).join(", ")}]
                  </strong>
                </div>
                <div className="math-card wide">
                  <span>Pesos Atualizados (w - η·∂L/∂w) & Bias</span>
                  <strong>
                    w = [{stepResult.updatedWeights?.map((w) => w.toFixed(6)).join(", ")}] · b ={" "}
                    {stepResult.updatedBias?.toFixed(6)}
                  </strong>
                  {!stepResult.trainable && (
                    <small className="warn-text">
                      Função degrau possui derivada nula: pesos não são atualizados por gradiente.
                    </small>
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <span className="eyebrow">EXPERIMENTO NÃO LINEAR</span>
            <h2>Treinamento Real XOR (MLP 2→4→1)</h2>
          </div>
          <FlaskConical size={18} color="#63dcb1" />
        </div>
        <p className="muted">
          Verifica a convergência real do Backpropagation + SGD em uma tarefa não
          linearmente separável executada diretamente pelo núcleo matemático.
        </p>

        <div className="form-grid two-col">
          <label>
            <span>Learning Rate (η)</span>
            <input value={xorLr} onChange={(e) => setXorLr(e.target.value)} />
          </label>
          <label>
            <span>Máximo de Épocas</span>
            <input
              value={xorEpochs}
              onChange={(e) => setXorEpochs(e.target.value)}
            />
          </label>
        </div>

        <div className="btn-row">
          <button
            className="btn-primary"
            onClick={runXorExperiment}
            disabled={xorBusy}
          >
            <Play size={14} />{" "}
            {xorBusy ? "Treinando MLP..." : "Treinar Rede XOR"}
          </button>
        </div>

        {xorResult && (
          <div className="xor-results">
            <div className="xor-summary">
              <span>
                Épocas: <strong>{xorResult.epochsRun}</strong>
              </span>
              <span>
                Convergiu:{" "}
                <strong>{xorResult.converged ? "Sim" : "Não"}</strong>
              </span>
              <span>
                Perda final: <strong>{xorResult.finalLoss}</strong>
              </span>
            </div>

            <LossChart
              points={[...xorResult.history].reverse().map((h) => ({
                loss: h.loss,
              }))}
              title="Curva de Perda — XOR"
            />

            <table className="xor-table">
              <thead>
                <tr>
                  <th>Entrada</th>
                  <th>Alvo</th>
                  <th>Predição Rede</th>
                  <th>Erro</th>
                </tr>
              </thead>
              <tbody>
                {xorResult.predictions.map((p, idx) => (
                  <tr key={idx}>
                    <td>[{p.inputs.join(", ")}]</td>
                    <td>{p.target}</td>
                    <td>{p.prediction.toFixed(4)}</td>
                    <td>{Math.abs(p.target - p.prediction).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="panel" style={{ gridColumn: "1 / -1" }}>
        <div className="panel-head">
          <div>
            <span className="eyebrow">PERCEPTRON CLÁSSICO (BRUNO CARLOTO, 2022)</span>
            <h2>Regra W(k+1) = W(k) + η × erro × Xb(k) — Portas AND / OR</h2>
          </div>
          <FlaskConical size={18} color="#63dcb1" />
        </div>
        <div className="form-grid">
          <label>
            <span>Problema Linear</span>
            <select
              value={pGate}
              onChange={(e) => setPGate(e.target.value as "AND" | "OR")}
            >
              <option value="AND">Porta Lógica AND</option>
              <option value="OR">Porta Lógica OR</option>
            </select>
          </label>
          <label>
            <span>Função Degrau</span>
            <select
              value={pFn}
              onChange={(e) =>
                setPFn(e.target.value as "step" | "bipolar_step")
              }
            >
              <option value="step">Degrau Binário (0 / 1)</option>
              <option value="bipolar_step">Degrau Bipolar (-1 / 1)</option>
            </select>
          </label>
          <label>
            <span>Taxa de Aprendizagem (η)</span>
            <input value={pLr} onChange={(e) => setPLr(e.target.value)} />
          </label>
        </div>
        <div className="btn-row">
          <button
            className="btn-primary"
            onClick={runPerceptronExperiment}
            disabled={pBusy}
          >
            <Play size={14} />{" "}
            {pBusy ? "Treinando Perceptron..." : `Treinar Perceptron (${pGate})`}
          </button>
          <button
            className="btn-secondary"
            onClick={runSigmoidAndExperiment}
            disabled={sigAndBusy}
          >
            <Zap size={14} />{" "}
            {sigAndBusy ? "Treinando Sigmoid+BCE..." : "Treinar AND (Sigmoid + BCE)"}
          </button>
        </div>
        {sigAndResult && (
          <div className="xor-results">
            <div className="xor-summary">
              <span>
                Perda BCE: <strong>{sigAndResult.initialLoss}</strong> →{" "}
                <strong>{sigAndResult.finalLoss}</strong>
              </span>
              <span>
                Pesos: [{sigAndResult.initialWeights.map((w) => w.toFixed(2)).join(", ")}] →{" "}
                <strong>[{sigAndResult.finalWeights.map((w) => w.toFixed(3)).join(", ")}]</strong>
              </span>
              <span>
                Bias: {sigAndResult.initialBias.toFixed(2)} →{" "}
                <strong>{sigAndResult.finalBias.toFixed(3)}</strong>
              </span>
              <span>Épocas: <strong>{sigAndResult.epochsRun}</strong></span>
            </div>
            <LossChart
              points={[...sigAndResult.history].reverse().map((h) => ({ loss: h.loss }))}
              title="Curva de Perda BCE — AND (Sigmoid)"
            />
            <table className="xor-table">
              <thead>
                <tr>
                  <th>Entrada</th>
                  <th>Alvo</th>
                  <th>Probabilidade σ(z)</th>
                  <th>Classe</th>
                </tr>
              </thead>
              <tbody>
                {sigAndResult.predictions.map((row, idx) => (
                  <tr key={idx}>
                    <td>[{row.inputs.join(", ")}]</td>
                    <td>{row.target}</td>
                    <td>{row.probability.toFixed(4)}</td>
                    <td>{row.label}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {pResult && (
          <div className="xor-results">
            <div className="xor-summary">
              <span>
                Convergiu: <strong>{pResult.converged ? "Sim" : "Não"}</strong>
              </span>
              <span>
                Épocas: <strong>{pResult.epochsRun}</strong>
              </span>
              <span>
                Pesos finais:{" "}
                <strong>
                  [{pResult.finalWeights.map((w) => w.toFixed(3)).join(", ")}]
                </strong>
              </span>
              <span>
                Bias final: <strong>{pResult.finalBias.toFixed(3)}</strong>
              </span>
            </div>
            <table className="xor-table">
              <thead>
                <tr>
                  <th>Entrada</th>
                  <th>u = Σwᵢxᵢ + b</th>
                  <th>Alvo</th>
                  <th>Saída f(u)</th>
                </tr>
              </thead>
              <tbody>
                {pResult.predictions.map((row, idx) => (
                  <tr key={idx}>
                    <td>[{row.inputs.join(", ")}]</td>
                    <td>{row.u.toFixed(4)}</td>
                    <td>{row.target}</td>
                    <td>{row.output}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

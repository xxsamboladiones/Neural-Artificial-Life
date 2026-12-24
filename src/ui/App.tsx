import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Brain,
  FlaskConical,
  Network,
  Send,
  Sliders,
  Sparkles,
  Pencil,
  Trash2,
  Undo2,
  Save,
  X,
} from "lucide-react";
import { ExperimentLab } from "./ExperimentLab";
import { LossChart } from "./LossChart";
import { NeuralMap } from "./NeuralMap";
import { PlatformStudio } from "./PlatformStudio";
import { LifeObservatory } from "./LifeObservatory";

type ActivationFn = "sigmoid" | "relu" | "step" | "bipolar_step" | "tanh" | "linear";

interface Neuron {
  id: string;
  label: string;
  kind: string;
  layer: number;
  bias: number;
  z: number;
  activation: number;
  activationFn: ActivationFn;
  gradient: number;
  importance: number;
  activationHistory?: Array<{ timestamp: string; z: number; activation: number }>;
  learningHistory?: Array<{
    timestamp: string;
    biasBefore: number;
    biasAfter: number;
    gradient: number;
    reason: string;
  }>;
  created_at: string;
  last_active: string;
}

interface Synapse {
  id: string;
  source_id: string;
  target_id: string;
  weight: number;
  gradient: number;
  uses: number;
  changeHistory?: Array<{
    timestamp: string;
    weightBefore: number;
    weightAfter: number;
    delta: number;
    reason: string;
    originType?: "explicit_relation" | "cooccurrence" | "manual" | "unknown";
    actor?: "learning_engine" | "operator" | "system";
    sourceExperienceId?: string;
    evidenceText?: string;
    evidenceSource?: "user" | "assistant" | "external" | "unverified";
    relationType?: string;
  }>;
}

interface EvaluationRecord {
  id: string;
  cueConcepts: string[];
  expectedConcept: string;
  predictedConcepts: string[];
  category:
    | "correct_prediction"
    | "incorrect_prediction"
    | "recovered_association"
    | "unknown_association";
  confidence: number;
  timestamp: string;
}

interface Stats {
  neurons: number;
  synapses: number;
  experiences: number;
  active: number;
  averageWeight: number;
  averageBias: number;
  averageActivation: number;
  learningRate: number;
  currentLoss: number | null;
  memoryMB?: number;
  lastProcessingMs?: number;
  associativeRecallRate: number;
  associativeMetricsScope?: string;
  associativeMetrics: {
    totalEvaluations: number;
    correctPredictions: number;
    recoveredAssociations: number;
    incorrectPredictions: number;
    unknownAssociations: number;
    recallRate: number;
  };
}

interface BrainApiState {
  neurons: Neuron[];
  synapses: Synapse[];
  lossHistory: Array<{ timestamp: string; loss: number; source: string }>;
  evaluations: EvaluationRecord[];
  config: {
    learningRate: number;
    hebbianRate: number;
    decayRate: number;
    defaultActivation: ActivationFn;
  };
  stats: Stats;
}

interface Conversation {
  id: string;
  title: string;
  updated_at: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
}

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:3001";

export default function App() {
  const [tab, setTab] = useState<"life" | "network" | "lab" | "platform">("life");
  const [state, setState] = useState<BrainApiState | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedSynapseId, setSelectedSynapseId] = useState<string | null>(null);
  const [editingSynapseId, setEditingSynapseId] = useState<string | null>(null);
  const [editSynapseWeight, setEditSynapseWeight] = useState("");
  const [synapseBusyId, setSynapseBusyId] = useState<string | null>(null);
  const [operatorToken, setOperatorToken] = useState(() => {
    try {
      return typeof window === "undefined" ? "" : window.sessionStorage.getItem("neuralBrainOperatorToken") ?? "";
    } catch {
      return "";
    }
  });
  const [editBias, setEditBias] = useState("");
  const [editFn, setEditFn] = useState<ActivationFn>("sigmoid");
  const [lrInput, setLrInput] = useState("0.12");

  const [message, setMessage] = useState("");
  const [directConcepts, setDirectConcepts] = useState("");
  const [reply, setReply] = useState("");
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationMessages, setConversationMessages] = useState<ChatMessage[]>([]);
  const chatContentRef = useRef<HTMLDivElement | null>(null);
  const [recoveredCount, setRecoveredCount] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [events, setEvents] = useState<string[]>([]);
  const [signalEdges, setSignalEdges] = useState<Set<string>>(new Set());

  useEffect(() => {
    try {
      if (operatorToken.trim()) window.sessionStorage.setItem("neuralBrainOperatorToken", operatorToken.trim());
      else window.sessionStorage.removeItem("neuralBrainOperatorToken");
    } catch {
      // A interface continua funcional mesmo quando o navegador bloqueia storage.
    }
  }, [operatorToken]);

  function operatorHeaders(json = false): Record<string, string> {
    return {
      ...(json ? { "Content-Type": "application/json" } : {}),
      ...(operatorToken.trim() ? { Authorization: `Bearer ${operatorToken.trim()}` } : {}),
    };
  }

  function operatorError(status: number, message: string, fallback: string): Error {
    if (status === 401) {
      return new Error("A API exige token de operação. Informe o NEURAL_BRAIN_API_TOKEN no campo Token API do cabeçalho.");
    }
    return new Error(message || fallback);
  }

  async function refresh() {
    try {
      const r = await fetch(`${API}/api/state`);
      const data = (await r.json()) as BrainApiState;
      setState(data);
      if (data.config?.learningRate !== undefined) {
        setLrInput(String(data.config.learningRate));
      }
      setError("");
    } catch {
      setError(
        "Não foi possível conectar à API. Inicie o servidor e verifique o Ollama."
      );
    }
  }

  async function refreshConversations() {
    try {
      const r = await fetch(`${API}/api/conversations`);
      const data = await r.json();
      setConversations(data.conversations ?? []);
    } catch { /* Histórico fica indisponível até a API responder. */ }
  }

  async function openConversation(id: string) {
    const r = await fetch(`${API}/api/conversations/${id}/messages`);
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "Não foi possível abrir a conversa.");
    setConversationId(id);
    setConversations((items) => [data.conversation, ...items.filter((c) => c.id !== id)]);
    setConversationMessages(data.messages ?? []);
    setReply("");
  }

  function startConversation() {
    setConversationId(null);
    setConversationMessages([]);
    setReply("");
    setRecoveredCount(0);
  }

  useEffect(() => {
    const container = chatContentRef.current;
    if (container) {
      container.scrollTo({ top: container.scrollHeight, behavior: "smooth" });
    }
  }, [conversationMessages, busy, reply]);

  useEffect(() => {
    refresh();
    refreshConversations();
    const t = setInterval(() => {
      if (tab !== "platform") void refresh();
    }, 5000);
    return () => clearInterval(t);
  }, [tab]);

  const selectedNeuron = useMemo(
    () => state?.neurons.find((n) => n.id === selectedId) ?? null,
    [state, selectedId]
  );

  const selectedSynapse = useMemo(
    () => state?.synapses.find((s) => s.id === selectedSynapseId) ?? null,
    [state, selectedSynapseId]
  );

  const selectedSynapseCreation = useMemo(
    () => selectedSynapse?.changeHistory?.find((entry) => entry.reason.startsWith("created:")) ?? null,
    [selectedSynapse]
  );

  const selectedNeuronSynapses = useMemo(
    () => (state?.synapses ?? []).filter(
      (synapse) => synapse.source_id === selectedId || synapse.target_id === selectedId
    ),
    [state, selectedId]
  );

  const neuronLabelById = useMemo(
    () => new Map((state?.neurons ?? []).map((n) => [n.id, n.label])),
    [state]
  );

  useEffect(() => {
    if (selectedNeuron) {
      setEditBias(String(selectedNeuron.bias));
      setEditFn(selectedNeuron.activationFn);
    }
  }, [selectedNeuron?.id]);

  async function sendChat() {
    if (!message.trim() || busy) return;
    setBusy(true);
    setError("");
    setReply("");
    try {
      const r = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          conversationId,
          requestId: crypto.randomUUID(),
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Falha ao processar.");
      setReply(data.reply);
      setConversationId(data.conversationId);
      setRecoveredCount(data.context?.episodicCount ?? 0);
      setConversationMessages((items) => [
        ...items,
        { id: crypto.randomUUID(), role: "user", content: message, timestamp: new Date().toISOString() },
        { id: crypto.randomUUID(), role: "assistant", content: data.reply, timestamp: new Date().toISOString() },
      ]);

      const edgeKeys = new Set<string>(
        (data.signals || []).map(
          (s: { from: string; to: string }) => `${s.from}->${s.to}`
        )
      );
      setSignalEdges(edgeKeys);

      const activatedLabels = (data.activated || []).map(
        (a: { label: string; activation: number }) =>
          `${a.label} (${a.activation.toFixed(2)})`
      );
      const evalInfo = data.evaluation
        ? ` | Avaliação: ${data.evaluation.category}`
        : "";
      setEvents((old) =>
        [
          `Entrada: ${message}`,
          `Conceitos extraídos: ${(data.concepts || []).join(", ")}${evalInfo}`,
          `Neurônios ativados: ${activatedLabels.join(", ") || "nenhum"}`,
          ...old,
        ].slice(0, 24)
      );
      setMessage("");
      await refresh();
      await refreshConversations();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro desconhecido.");
    } finally {
      setBusy(false);
    }
  }

  async function sendDirectConcepts() {
    const concepts = directConcepts
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!concepts.length || busy) return;
    setBusy(true);
    setError("");
    try {
      const r = await fetch(`${API}/api/learn`, {
        method: "POST",
        headers: operatorHeaders(true),
        body: JSON.stringify({
          input: `Ensino direto: ${concepts.join(", ")}`,
          concepts,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw operatorError(r.status, data.error, "Falha ao ensinar conceitos.");
      const edgeKeys = new Set<string>(
        (data.signals || []).map(
          (s: { from: string; to: string }) => `${s.from}->${s.to}`
        )
      );
      setSignalEdges(edgeKeys);
      setEvents((old) =>
        [
          `Treino direto (sem LLM): ${concepts.join(", ")}`,
          ...old,
        ].slice(0, 24)
      );
      setDirectConcepts("");
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro desconhecido.");
    } finally {
      setBusy(false);
    }
  }

  async function saveNeuronParams() {
    if (!selectedNeuron) return;
    try {
      const r = await fetch(`${API}/api/neurons/${selectedNeuron.id}`, {
        method: "PATCH",
        headers: operatorHeaders(true),
        body: JSON.stringify({
          bias: Number(editBias),
          activationFn: editFn,
        }),
      });
      if (!r.ok) throw operatorError(r.status, "", "Falha ao atualizar neurônio.");
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao salvar neurônio.");
    }
  }

  function beginEditSynapse(synapse: Synapse) {
    setEditingSynapseId(synapse.id);
    setEditSynapseWeight(String(synapse.weight));
  }

  async function saveSynapseWeight(synapseId: string) {
    const weight = Number(editSynapseWeight);
    if (!Number.isFinite(weight)) {
      setError("O peso da sinapse deve ser um número válido.");
      return;
    }
    setSynapseBusyId(synapseId);
    try {
      const r = await fetch(`${API}/api/synapses/${synapseId}`, {
        method: "PATCH",
        headers: operatorHeaders(true),
        body: JSON.stringify({ weight }),
      });
      const data = await r.json();
      if (!r.ok) throw operatorError(r.status, data.error, "Falha ao editar sinapse.");
      setEditingSynapseId(null);
      setEvents((old) => [
        `Sinapse editada: novo peso ${data.synapse.weight.toFixed(4)}`,
        ...old,
      ].slice(0, 24));
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao editar sinapse.");
    } finally {
      setSynapseBusyId(null);
    }
  }

  async function undoSynapseChange(synapse: Synapse) {
    setSynapseBusyId(synapse.id);
    try {
      const r = await fetch(`${API}/api/synapses/${synapse.id}/undo`, {
        method: "POST",
        headers: operatorHeaders(),
      });
      const data = await r.json();
      if (!r.ok) throw operatorError(r.status, data.error, "Falha ao desfazer sinapse.");
      if (data.removedConnection && selectedSynapseId === synapse.id) setSelectedSynapseId(null);
      if (data.removedConnection && editingSynapseId === synapse.id) setEditingSynapseId(null);
      setEvents((old) => [
        data.removedConnection
          ? `Conexão desfeita: ${neuronLabelById.get(synapse.source_id) ?? "neurônio"} → ${neuronLabelById.get(synapse.target_id) ?? "neurônio"}`
          : `Sinapse desfeita: peso restaurado para ${data.synapse.weight.toFixed(4)}`,
        ...old,
      ].slice(0, 24));
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao desfazer sinapse.");
    } finally {
      setSynapseBusyId(null);
    }
  }

  async function deleteSynapse(synapse: Synapse) {
    const source = neuronLabelById.get(synapse.source_id) ?? synapse.source_id.slice(0, 6);
    const target = neuronLabelById.get(synapse.target_id) ?? synapse.target_id.slice(0, 6);
    if (!window.confirm(`Excluir permanentemente a sinapse "${source} → ${target}"?`)) {
      return;
    }
    setSynapseBusyId(synapse.id);
    try {
      const r = await fetch(`${API}/api/synapses/${synapse.id}`, {
        method: "DELETE",
        headers: operatorHeaders(),
      });
      const data = await r.json();
      if (!r.ok) throw operatorError(r.status, data.error, "Falha ao excluir sinapse.");
      if (selectedSynapseId === synapse.id) setSelectedSynapseId(null);
      if (editingSynapseId === synapse.id) setEditingSynapseId(null);
      setEvents((old) => [
        `Sinapse excluída: ${source} → ${target}`,
        ...old,
      ].slice(0, 24));
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao excluir sinapse.");
    } finally {
      setSynapseBusyId(null);
    }
  }

  async function saveLearningRate() {
    try {
      const r = await fetch(`${API}/api/config`, {
        method: "POST",
        headers: operatorHeaders(true),
        body: JSON.stringify({ learningRate: Number(lrInput) }),
      });
      if (!r.ok) throw operatorError(r.status, "", "Falha ao atualizar taxa de aprendizado.");
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao atualizar config.");
    }
  }

  async function triggerDecay() {
    try {
      const r = await fetch(`${API}/api/decay`, { method: "POST", headers: operatorHeaders() });
      if (!r.ok) throw operatorError(r.status, "", "Falha ao aplicar decaimento.");
      await refresh();
    } catch {
      setError("Falha ao aplicar decaimento.");
    }
  }

  async function handleConnectNeurons(
    sourceId: string,
    targetId: string,
    weight: number
  ) {
    try {
      const r = await fetch(`${API}/api/synapses`, {
        method: "POST",
        headers: operatorHeaders(true),
        body: JSON.stringify({ sourceId, targetId, weight }),
      });
      const data = await r.json();
      if (!r.ok) throw operatorError(r.status, data.error, "Falha ao conectar neurônios.");
      const srcLabel = neuronLabelById.get(sourceId) ?? sourceId.slice(0, 6);
      const dstLabel = neuronLabelById.get(targetId) ?? targetId.slice(0, 6);
      setEvents((old) =>
        [
          `Conexão manual: ${srcLabel} → ${dstLabel} (peso ${weight})`,
          ...old,
        ].slice(0, 24)
      );
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao criar sinapse.");
    }
  }

  return (
    <main className="shell">
      <header>
        <div className="brand">
          <div className="logo">
            <Brain size={23} />
          </div>
          <div>
            <h1>NEURAL ARTIFICIAL LIFE</h1>
            <p>Persistent artificial life and evolution ecosystem</p>
          </div>
        </div>
        <nav className="nav-tabs">
          <button className={tab === "life" ? "active" : ""} onClick={() => setTab("life")}><Activity size={14} /> Vida Artificial</button>
          <button
            className={tab === "network" ? "active" : ""}
            onClick={() => setTab("network")}
          >
            <Network size={14} /> Rede & Chat
          </button>
          <button
            className={tab === "platform" ? "active" : ""}
            onClick={() => setTab("platform")}
          >
            <Brain size={14} /> Agents Studio
          </button>
          <button
            className={tab === "lab" ? "active" : ""}
            onClick={() => setTab("lab")}
          >
            <FlaskConical size={14} /> Laboratório
          </button>
        </nav>
        <div className="status">
          <label className="operator-token">
            <span>Token API</span>
            <input
              type="password"
              value={operatorToken}
              onChange={(event) => setOperatorToken(event.target.value)}
              placeholder="Opcional"
              aria-label="Token de operação da API"
              autoComplete="off"
              spellCheck={false}
              title="Preencha somente quando NEURAL_BRAIN_API_TOKEN estiver configurado no servidor."
            />
          </label>
          <i /> LOCAL SYSTEM
        </div>
      </header>

      {error && <div className="error">{error}</div>}

      {tab !== "life" && <section className="stats">
        <Metric
          icon={<Network size={16} />}
          label="NEURÔNIOS"
          value={state?.stats.neurons ?? "—"}
        />
        <Metric
          icon={<Activity size={16} />}
          label="SINAPSES"
          value={state?.stats.synapses ?? "—"}
        />
        <Metric
          icon={<Sparkles size={16} />}
          label="ATIVOS / MÉDIA"
          value={
            state
              ? `${state.stats.active} (${state.stats.averageActivation})`
              : "—"
          }
        />
        <Metric
          icon={<Activity size={16} />}
          label="PESO MÉDIO"
          value={state?.stats.averageWeight ?? "—"}
        />
        <Metric
          icon={<Sliders size={16} />}
          label="BIAS MÉDIO"
          value={state?.stats.averageBias ?? "—"}
        />
        <Metric
          icon={<Brain size={16} />}
          label="ERRO ATUAL"
          value={
            state?.stats.currentLoss !== null &&
            state?.stats.currentLoss !== undefined
              ? state.stats.currentLoss.toFixed(5)
              : "—"
          }
        />
        <Metric
          icon={<Brain size={16} />}
          label="EXPERIÊNCIAS"
          value={state?.stats.experiences ?? "—"}
        />
      </section>}

      {tab === "life" ? (
        <LifeObservatory apiBase={API} headers={operatorHeaders} />
      ) : tab === "platform" ? (
        <PlatformStudio apiBase={API} operatorHeaders={operatorHeaders} />
      ) : tab === "lab" ? (
        <ExperimentLab apiBase={API} />
      ) : (
        <>
          <section className="layout">
            <div className="panel graph-panel">
              <NeuralMap
                neurons={state?.neurons ?? []}
                synapses={state?.synapses ?? []}
                selectedNeuronId={selectedId}
                selectedSynapseId={selectedSynapseId}
                signalEdges={signalEdges}
                onSelectNeuron={(id) => {
                  setSelectedId(id);
                  setSelectedSynapseId(null);
                }}
                onSelectSynapse={(id) => {
                  setSelectedSynapseId(id);
                  setSelectedId(null);
                }}
                onConnectNeurons={handleConnectNeurons}
                onRefresh={refresh}
              />

              {selectedNeuron && (
                <div className="inspector">
                  <div className="inspector-head">
                    <strong>Neurônio: {selectedNeuron.label}</strong>
                    <span>
                      z = {selectedNeuron.z.toFixed(4)} · σ(z) ={" "}
                      {selectedNeuron.activation.toFixed(4)} · grad ={" "}
                      {selectedNeuron.gradient.toFixed(5)}
                    </span>
                  </div>
                  <div className="inspector-controls">
                    <label>
                      <span>Bias</span>
                      <input
                        value={editBias}
                        onChange={(e) => setEditBias(e.target.value)}
                      />
                    </label>
                    <label>
                      <span>Ativação</span>
                      <select
                        value={editFn}
                        onChange={(e) =>
                          setEditFn(e.target.value as ActivationFn)
                        }
                      >
                        <option value="sigmoid">Sigmoide</option>
                        <option value="relu">ReLU</option>
                        <option value="step">Degrau Binário</option>
                        <option value="bipolar_step">Degrau Bipolar</option>
                        <option value="tanh">Tanh</option>
                        <option value="linear">Linear</option>
                      </select>
                    </label>
                    <button className="btn-secondary" onClick={saveNeuronParams}>
                      Aplicar
                    </button>
                  </div>

                  <div className="neuron-synapses">
                    <div className="synapse-section-head">
                      <strong>Sinapses conectadas ({selectedNeuronSynapses.length})</strong>
                      <small>Conexões de entrada e saída deste neurônio.</small>
                    </div>
                    {selectedNeuronSynapses.length === 0 ? (
                      <small className="muted">Este neurônio ainda não possui sinapses.</small>
                    ) : (
                      <div className="synapse-context-list">
                        {selectedNeuronSynapses.map((synapse) => {
                          const source = neuronLabelById.get(synapse.source_id) ?? synapse.source_id.slice(0, 6);
                          const target = neuronLabelById.get(synapse.target_id) ?? synapse.target_id.slice(0, 6);
                          const isEditing = editingSynapseId === synapse.id;
                          const isBusy = synapseBusyId === synapse.id;
                          const latestChange = synapse.changeHistory?.[0];
                          const canUndo = !latestChange || !latestChange.reason.startsWith("undo:");
                          const undoLabel = latestChange ? "Desfazer alteração" : "Desfazer conexão";

                          return (
                            <div className="synapse-context-item" key={synapse.id}>
                              <div className="synapse-context-main">
                                <strong>{source} → {target}</strong>
                                <span>
                                  peso {synapse.weight.toFixed(4)} · grad {synapse.gradient.toFixed(5)} · usos {synapse.uses}
                                </span>
                                {isEditing && (
                                  <label className="synapse-weight-editor">
                                    <span>Novo peso (-5 a 5)</span>
                                    <input
                                      type="number"
                                      min="-5"
                                      max="5"
                                      step="0.01"
                                      value={editSynapseWeight}
                                      onChange={(e) => setEditSynapseWeight(e.target.value)}
                                    />
                                  </label>
                                )}
                              </div>
                              <div className="synapse-context-actions">
                                {isEditing ? (
                                  <>
                                    <button
                                      className="btn-secondary"
                                      onClick={() => void saveSynapseWeight(synapse.id)}
                                      disabled={isBusy}
                                    >
                                      <Save size={12} /> Salvar
                                    </button>
                                    <button
                                      className="btn-secondary"
                                      onClick={() => setEditingSynapseId(null)}
                                      disabled={isBusy}
                                    >
                                      <X size={12} /> Cancelar
                                    </button>
                                  </>
                                ) : (
                                  <>
                                    <button
                                      className="btn-secondary"
                                      onClick={() => beginEditSynapse(synapse)}
                                      disabled={isBusy}
                                      title="Editar o peso desta sinapse"
                                    >
                                      <Pencil size={12} /> Editar
                                    </button>
                                    <button
                                      className="btn-secondary"
                                      onClick={() => void undoSynapseChange(synapse)}
                                      disabled={!canUndo || isBusy}
                                      title={canUndo ? (latestChange ? "Desfazer a última alteração de peso" : "Remover a conexão recém-criada") : "A última alteração já foi desfeita"}
                                    >
                                      <Undo2 size={12} /> {undoLabel}
                                    </button>
                                    <button
                                      className="btn-danger"
                                      onClick={() => void deleteSynapse(synapse)}
                                      disabled={isBusy}
                                      title="Excluir permanentemente esta sinapse"
                                    >
                                      <Trash2 size={12} /> Excluir
                                    </button>
                                  </>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {selectedSynapse && (
                <div className="inspector">
                  <div className="inspector-head">
                    <strong>
                      Sinapse:{" "}
                      {neuronLabelById.get(selectedSynapse.source_id) ??
                        selectedSynapse.source_id.slice(0, 6)}{" "}
                      →{" "}
                      {neuronLabelById.get(selectedSynapse.target_id) ??
                        selectedSynapse.target_id.slice(0, 6)}
                    </strong>
                    <span>
                      peso = {selectedSynapse.weight.toFixed(4)} · grad ={" "}
                      {selectedSynapse.gradient.toFixed(5)} · usos ={" "}
                      {selectedSynapse.uses}
                    </span>
                  </div>
                  <div className="observer-provenance">
                    <span className="eyebrow">NEURAL OBSERVER · ORIGEM DA CONEXÃO</span>
                    <strong>
                      {!selectedSynapseCreation
                        ? "Origem desconhecida — conexão anterior ao registro de proveniência"
                        : selectedSynapseCreation.originType === "explicit_relation"
                          ? "Relação explícita validada na mensagem do usuário"
                          : selectedSynapseCreation.originType === "cooccurrence"
                            ? "Associação por coocorrência na mesma experiência"
                            : selectedSynapseCreation.originType === "manual"
                              ? "Conexão criada manualmente pelo operador"
                              : "Origem registrada"}
                    </strong>
                    {selectedSynapseCreation?.actor && (
                      <small>Responsável: {selectedSynapseCreation.actor}</small>
                    )}
                    {selectedSynapseCreation?.relationType && (
                      <small>Relação: {selectedSynapseCreation.relationType}</small>
                    )}
                    {selectedSynapseCreation?.sourceExperienceId && (
                      <small>Experiência de origem: {selectedSynapseCreation.sourceExperienceId}</small>
                    )}
                    {selectedSynapseCreation?.evidenceText && (
                      <blockquote>{selectedSynapseCreation.evidenceText}</blockquote>
                    )}
                  </div>
                  {selectedSynapse.changeHistory &&
                  selectedSynapse.changeHistory.length > 0 ? (
                    <div className="events" style={{ maxHeight: 90, marginTop: 6 }}>
                      {selectedSynapse.changeHistory.slice(0, 5).map((h, i) => (
                        <div key={i}>
                          {h.reason}: {h.weightBefore.toFixed(4)} →{" "}
                          {h.weightAfter.toFixed(4)} (Δ{" "}
                          {h.delta >= 0 ? "+" : ""}
                          {h.delta.toFixed(4)})
                        </div>
                      ))}
                    </div>
                  ) : (
                    <small className="muted">
                      Sem alterações registradas nesta sinapse.
                    </small>
                  )}
                </div>
              )}
            </div>

            <div className="panel chat-panel">
              <div className="panel-head">
                <div>
                  <span className="eyebrow">INTERFACE LLM & REDE</span>
                  <h2>Conversa & Aprendizado</h2>
                </div>
                <span className="pill">OLLAMA · QWEN 2.5</span>
              </div>
              <div className="direct-teach">
                <button className="btn-secondary" onClick={startConversation}>Nova conversa</button>
                <select
                  aria-label="Conversas anteriores"
                  value={conversationId ?? ""}
                  onChange={(e) => e.target.value && openConversation(e.target.value).catch((err) => setError(err.message))}
                >
                  <option value="">Abrir conversa anterior…</option>
                  {conversations.map((c) => <option key={c.id} value={c.id}>{c.title} · {new Date(c.updated_at).toLocaleDateString()}</option>)}
                </select>
              </div>
              <div className="chat-content" ref={chatContentRef}>
                <div className="intro">
                  <Brain size={24} />
                  <b>Ensine o Neural Brain</b>
                  <p>
                    A LLM extrai conceitos e formula respostas; a rede neural
                    executa os cálculos matemáticos, propaga ativações e aprende
                    de forma independente.
                  </p>
                </div>
                {conversationMessages.map((item) => (
                  <div className={item.role === "assistant" ? "reply" : "intro"} key={item.id}>
                    <b>{item.role === "assistant" ? "NEURAL BRAIN" : "VOCÊ"}</b>
                    <p>{item.content}</p>
                  </div>
                ))}
                {reply && conversationMessages.length === 0 && (
                  <div className="reply">
                    <b>NEURAL BRAIN</b>
                    <p>{reply}</p>
                  </div>
                )}
                {recoveredCount > 0 && <small className="muted">Contexto episódico recuperado: {recoveredCount} mensagens.</small>}
              </div>
              <div className="composer">
                <textarea
                  value={message}
                  onChange={(e) => setMessage(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      sendChat();
                    }
                  }}
                  placeholder="Converse via Ollama (ex.: Gosto de música eletrônica e sintetizadores)..."
                />
                <button
                  onClick={sendChat}
                  disabled={busy || !message.trim()}
                  title="Enviar para LLM + Rede"
                >
                  <Send size={17} />
                </button>
              </div>
              <div className="direct-teach">
                <input
                  value={directConcepts}
                  onChange={(e) => setDirectConcepts(e.target.value)}
                  placeholder="Ou ensine conceitos direto na rede sem LLM (ex.: café, energia, foco)"
                />
                <button
                  className="btn-secondary"
                  onClick={sendDirectConcepts}
                  disabled={busy || !directConcepts.trim()}
                >
                  Treinar Rede
                </button>
              </div>
              {busy && (
                <small className="muted">
                  Processando cálculos neurais e consultando interface...
                </small>
              )}
            </div>
          </section>

          <section className="tech-grid">
            <div className="panel">
              <div className="panel-head">
                <div>
                  <span className="eyebrow">PAINEL TÉCNICO</span>
                  <h2>Convergência & Parâmetros</h2>
                </div>
                <div className="config-inline">
                  <span>η:</span>
                  <input
                    value={lrInput}
                    onChange={(e) => setLrInput(e.target.value)}
                  />
                  <button className="btn-secondary" onClick={saveLearningRate}>
                    Salvar η
                  </button>
                  <button className="btn-secondary" onClick={triggerDecay}>
                    Decaimento
                  </button>
                </div>
              </div>
              <LossChart points={state?.lossHistory ?? []} />
              {state?.stats.associativeMetrics && (
                <div className="eval-badges">
                  <span>
                    Corretas:{" "}
                    <strong>
                      {state.stats.associativeMetrics.correctPredictions}
                    </strong>
                  </span>
                  <span>
                    Recuperadas:{" "}
                    <strong>
                      {state.stats.associativeMetrics.recoveredAssociations}
                    </strong>
                  </span>
                  <span>
                    Incorretas:{" "}
                    <strong>
                      {state.stats.associativeMetrics.incorrectPredictions}
                    </strong>
                  </span>
                  <span>
                    Desconhecidas:{" "}
                    <strong>
                      {state.stats.associativeMetrics.unknownAssociations}
                    </strong>
                  </span>
                  <span>
                    Taxa de Recuperação (treino):{" "}
                    <strong>
                      {(
                        state.stats.associativeMetrics.recallRate * 100
                      ).toFixed(1)}
                      %
                    </strong>
                  </span>
                  {state.stats.memoryMB !== undefined && (
                    <span>
                      RAM Processo: <strong>{state.stats.memoryMB} MB</strong>
                    </span>
                  )}
                  {state.stats.lastProcessingMs !== undefined && (
                    <span>
                      Último Processamento:{" "}
                      <strong>{state.stats.lastProcessingMs} ms</strong>
                    </span>
                  )}
                  <small className="muted">
                    Métrica calculada sobre experiências usadas no treino; não representa validação independente.
                  </small>
                </div>
              )}
            </div>

            <div className="panel">
              <div className="panel-head">
                <div>
                  <span className="eyebrow">ATIVIDADE EM TEMPO REAL</span>
                  <h2>Registro de Experiências</h2>
                </div>
              </div>
              <div className="events">
                {events.length ? (
                  events.map((e, i) => <div key={i}>{e}</div>)
                ) : (
                  <p className="muted">
                    As interações, conceitos extraídos e neurônios ativados
                    aparecerão aqui.
                  </p>
                )}
              </div>
            </div>
          </section>
        </>
      )}

      <footer>
        NEURAL BRAIN v0.3 · Núcleo Matemático + Plasticidade Sináptica + SQLite
        Local
      </footer>
    </main>
  );
}

function Metric({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: React.ReactNode;
}) {
  return (
    <div className="panel metric">
      <div className="metric-icon">{icon}</div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

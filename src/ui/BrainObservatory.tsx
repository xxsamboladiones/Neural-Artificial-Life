import { useMemo, useState } from "react";
import { Activity, GitBranch, Brain, Radio } from "lucide-react";

type BrainNeuron = {
  id: string; label: string; kind: string; layer: number; bias: number;
  z: number; activation: number; importance: number; last_active: string;
  activationHistory: Array<{ timestamp: string; z: number; activation: number }>;
  learningHistory: Array<{ timestamp: string; reason: string; biasBefore: number; biasAfter: number; gradient: number }>;
};
type BrainSynapse = {
  id: string; source_id: string; target_id: string; weight: number;
  gradient: number; uses: number; created_at: string; updated_at: string;
  changeHistory: Array<{ timestamp: string; weightBefore: number; weightAfter: number; delta: number; reason: string; evidenceText?: string; originType?: string }>;
};
type BrainSignal = {
  from: string; to: string; weight: number; sourceActivation: number;
  weightedContribution: number; activation: number; activationDelta: number;
  propagated: boolean; stopReason: string; path: string[]; pathWeightProduct: number; step: number;
};
export type IndividualBrainData = {
  status: "available"; organismId: string; organismName: string; brainReference: string;
  summary: { organismId: string; experiences: number; concepts: number; associations: number };
  neurons: BrainNeuron[]; synapses: BrainSynapse[]; signals: BrainSignal[];
  activatedNeuronIds: string[]; cues: string[]; truncated: boolean;
  recalled: Array<{ label: string; activation: number }>;
};

export function BrainObservatory({ brain, onInspect }: {
  brain: IndividualBrainData;
  onInspect: (cues: string) => void;
}) {
  const [selectedNeuronId, setSelectedNeuronId] = useState<string | null>(null);
  const [cueInput, setCueInput] = useState(brain.cues.join(", "));
  const [showSignals, setShowSignals] = useState(true);
  const positions = useMemo(() => {
    const result = new Map<string, { x: number; y: number }>();
    const groups = new Map<number, BrainNeuron[]>();
    for (const neuron of brain.neurons) {
      const group = groups.get(neuron.layer) ?? [];
      group.push(neuron);
      groups.set(neuron.layer, group);
    }
    const layers = [...groups.keys()].sort((a, b) => a - b);
    if (layers.length > 1) {
      layers.forEach((layer, layerIndex) => {
        const nodes = groups.get(layer) ?? [];
        nodes.forEach((node, index) => {
          result.set(node.id, {
            x: 65 + (layerIndex / Math.max(1, layers.length - 1)) * 590,
            y: 55 + ((index + 1) / (nodes.length + 1)) * 310,
          });
        });
      });
    } else {
      const nodes = brain.neurons;
      nodes.forEach((node, index) => {
        const angle = index * 2.399963;
        const radius = Math.min(145, 24 + Math.sqrt(index + 1) * 24);
        result.set(node.id, { x: 360 + Math.cos(angle) * radius, y: 210 + Math.sin(angle) * radius });
      });
    }
    return result;
  }, [brain.neurons]);
  const neuronById = useMemo(() => new Map(brain.neurons.map((neuron) => [neuron.id, neuron])), [brain.neurons]);
  const selectedNeuron = selectedNeuronId ? neuronById.get(selectedNeuronId) : undefined;
  const signalEdges = useMemo(() => new Set(brain.signals.map((signal) => `${signal.from}->${signal.to}`)), [brain.signals]);
  const activeIds = useMemo(() => new Set(brain.activatedNeuronIds), [brain.activatedNeuronIds]);

  return <section className="brain-observatory">
    <div className="brain-observatory-head">
      <div><span className="eyebrow">BRAIN OBSERVATORY · CÉREBRO INDIVIDUAL</span><h3>{brain.organismName}</h3><small>{brain.organismId} · memória isolada</small></div>
      <div className="brain-observatory-actions">
        <input value={cueInput} onChange={(event) => setCueInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") onInspect(cueInput); }} placeholder="Pistas para propagar sinais"/>
        <button onClick={() => onInspect(cueInput)}>Propagar sinais</button>
      </div>
    </div>
    <div className="brain-observatory-metrics">
      <div><Brain size={15}/><b>{brain.summary.concepts}</b><span>neurônios</span></div>
      <div><GitBranch size={15}/><b>{brain.summary.associations}</b><span>sinapses</span></div>
      <div><Activity size={15}/><b>{brain.summary.experiences}</b><span>experiências</span></div>
      <div><Radio size={15}/><b>{brain.signals.length}</b><span>sinais nesta consulta</span></div>
    </div>
    {brain.neurons.length === 0
      ? <div className="brain-observatory-empty"><Brain size={28}/><strong>Cérebro ainda sem neurônios</strong><span>Este organismo ainda não registrou conceitos em sua memória.</span></div>
      : <>
        <div className="brain-map-toolbar"><strong>Mapa de Conexões & Sinais</strong><button onClick={() => setShowSignals((value) => !value)}>{showSignals ? "Ocultar sinais" : "Mostrar sinais"}</button><small>Selecione um neurônio para inspecionar.</small></div>
        <div className="brain-map-canvas">
          <svg viewBox="0 0 720 420" role="img" aria-label={`Mapa neural de ${brain.organismName}`}>
            <defs><marker id="brain-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6" fill="none" stroke="#5d7894" strokeWidth="1"/></marker></defs>
            {brain.synapses.map((edge) => {
              const from = positions.get(edge.source_id); const to = positions.get(edge.target_id);
              if (!from || !to) return null;
              const isSignal = showSignals && signalEdges.has(`${edge.source_id}->${edge.target_id}`);
              const selected = selectedNeuronId === edge.source_id || selectedNeuronId === edge.target_id;
              return <line key={edge.id} x1={from.x} y1={from.y} x2={to.x} y2={to.y}
                stroke={isSignal ? "#55e0b1" : edge.weight < 0 ? "#e47e86" : "#536981"}
                strokeWidth={isSignal ? 3 : Math.max(0.6, Math.min(3, Math.abs(edge.weight) * 2.4))}
                opacity={isSignal ? 1 : selected ? 0.85 : 0.34} markerEnd="url(#brain-arrow)">
                <title>{`Peso ${edge.weight.toFixed(4)} · usos ${edge.uses}`}</title>
              </line>;
            })}
            {brain.neurons.map((neuron) => {
              const point = positions.get(neuron.id); if (!point) return null;
              const active = showSignals && activeIds.has(neuron.id);
              const selected = selectedNeuronId === neuron.id;
              return <g key={neuron.id} onClick={() => setSelectedNeuronId(selected ? null : neuron.id)} style={{ cursor: "pointer" }}>
                {active && <circle cx={point.x} cy={point.y} r="17" fill="none" stroke="#55e0b1" strokeWidth="2" opacity="0.65"><animate attributeName="r" values="14;22;14" dur="2s" repeatCount="indefinite"/></circle>}
                <circle cx={point.x} cy={point.y} r={selected ? 10 : 7 + Math.min(3, neuron.activation * 3)}
                  fill={active ? "#55e0b1" : neuron.kind === "system" ? "#d6a86b" : "#7898c4"}
                  stroke={selected ? "#ffffff" : "#182b3e"} strokeWidth={selected ? 3 : 1.5}/>
                <text x={point.x} y={point.y - 13} textAnchor="middle" fill="#c5d5e2" fontSize="9">{neuron.label.slice(0, 20)}</text>
              </g>;
            })}
          </svg>
        </div>
        <div className="brain-map-legend"><span><i className="brain-legend-node"/> Neurônio</span><span><i className="brain-legend-signal"/> Sinal propagado</span><span><i className="brain-legend-inhibitory"/> Peso inibitório</span></div>
      </>}
    {brain.truncated && <small className="brain-observatory-warning">Visualização limitada aos primeiros 500 neurônios e 1.500 sinapses para proteger o desempenho.</small>}
    {selectedNeuron && <div className="brain-neuron-detail">
      <div><strong>{selectedNeuron.label}</strong><button onClick={() => setSelectedNeuronId(null)}>Fechar</button></div>
      <span>{selectedNeuron.kind} · camada {selectedNeuron.layer} · ativação {selectedNeuron.activation.toFixed(4)} · bias {selectedNeuron.bias.toFixed(4)}</span>
      <small>Última atividade: {new Date(selectedNeuron.last_active).toLocaleString()}</small>
      {selectedNeuron.learningHistory.length > 0 && <div className="brain-history-list"><b>Aprendizado recente</b>{selectedNeuron.learningHistory.map((entry, index) => <span key={index}>{entry.reason} · bias {entry.biasBefore.toFixed(3)} → {entry.biasAfter.toFixed(3)}</span>)}</div>}
    </div>}
    <div className="brain-signals-panel">
      <div className="brain-map-toolbar"><strong>Trilha de sinais</strong><small>{brain.cues.length ? `Pistas: ${brain.cues.join(", ")}` : "Informe pistas para observar a propagação."}</small></div>
      {brain.signals.length === 0 ? <p className="muted">Nenhum sinal calculado nesta consulta. Isso não significa ausência de sinapses.</p> :
        brain.signals.slice(0, 80).map((signal, index) => <div className="brain-signal-row" key={`${signal.from}-${signal.to}-${index}`}>
          <span>{neuronById.get(signal.from)?.label ?? signal.from.slice(0, 8)} → {neuronById.get(signal.to)?.label ?? signal.to.slice(0, 8)}</span>
          <b>{signal.weightedContribution.toFixed(4)}</b>
          <em className={signal.propagated ? "signal-ok" : "signal-stopped"}>{signal.propagated ? "propagado" : signal.stopReason.replaceAll("_", " ")}</em>
        </div>)}
    </div>
  </section>;
}

import { useCallback, useEffect, useState } from "react";
import { Activity, Play, Pause, SkipForward, Dna } from "lucide-react";
import { BrainObservatory, type IndividualBrainData } from "./BrainObservatory.js";

type Organism = { id: string; name: string; speciesId: string; generation: number; energy: number; integrity: number; curiosity: number; fitness: number; status: string; region: string; genome: Record<string, number>; parentIds: string[] };
type World = { tick: number; running: boolean; speedMs: number; resources: Record<string, number>; organisms: Organism[]; events: Array<{ id: string; type: string; detail: string; organismId: string; at: string }> };
export function LifeObservatory({ apiBase, headers }: { apiBase: string; headers: (json?: boolean) => Record<string, string> }) {
  const [world, setWorld] = useState<World | null>(null);
  const [error, setError] = useState("");
  const [selectedBrain, setSelectedBrain] = useState<IndividualBrainData | null>(null);
  const refresh = useCallback(async () => {
    try { const response = await fetch(`${apiBase}/api/life/world`); if (!response.ok) throw new Error("World unavailable"); setWorld(await response.json()); setError(""); }
    catch { setError("Não foi possível carregar o mundo artificial."); }
  }, [apiBase]);
  useEffect(() => { void refresh(); const timer = setInterval(() => void refresh(), 1500); return () => clearInterval(timer); }, [refresh]);
  async function act(path: string, body?: unknown) {
    const response = await fetch(`${apiBase}/api/life/${path}`, { method: path === "speed" ? "PATCH" : "POST", headers: headers(true), body: body ? JSON.stringify(body) : "{}" });
    const data = await response.json(); if (!response.ok) { setError(data.error ?? "Ação recusada."); return; } setWorld(data);
  }
  async function inspectBrain(organismId: string, cue = "") {
    try {
      const query = cue.trim() ? `?cues=${encodeURIComponent(cue.trim())}` : "";
      const response = await fetch(`${apiBase}/api/life/organisms/${organismId}/brain${query}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error ?? "Não foi possível abrir o cérebro.");
      if (data.status !== "available" || !Array.isArray(data.neurons) || !Array.isArray(data.synapses)) {
        throw new Error("A API não retornou dados válidos do cérebro individual.");
      }
      setSelectedBrain(data as IndividualBrainData);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Não foi possível consultar o cérebro individual.");
    }
  }
  const alive = world?.organisms.filter((item) => item.status === "alive") ?? [];
  const species = new Set(alive.map((item) => item.speciesId)).size;
  const generations = alive.reduce((max, item) => Math.max(max, item.generation), 0);
  return <div className="life-view">
    <div className="panel life-hero"><div><span className="eyebrow">NEURAL ARTIFICIAL LIFE · WORLD 01</span><h2>Um ecossistema em execução</h2><p>Organismos persistentes com genomas individuais, metabolismo, exploração e reprodução hereditária.</p></div>
      <div className="life-controls"><button onClick={() => void act(world?.running ? "pause" : "start")}><>{world?.running ? <Pause size={15}/> : <Play size={15}/>} {world?.running ? "Pausar" : "Iniciar"}</></button><button onClick={() => void act("step", { count: 1 })}><SkipForward size={15}/> Avançar tick</button></div></div>
    {error && <div className="error">{error}</div>}
    <section className="life-metrics"><Metric label="TICK" value={world?.tick ?? "—"}/><Metric label="VIVOS" value={alive.length}/><Metric label="ESPÉCIES" value={species}/><Metric label="GERAÇÃO MÁX." value={generations}/></section>
    <div className="life-columns">
      <section className="panel"><div className="panel-head"><h2>Organismos</h2><span>{alive.length} ativos</span></div><div className="organism-list">{alive.map((item) => <article className="organism-card" key={item.id}><div className="organism-title"><Dna size={16}/><strong>{item.name}</strong><span>G{item.generation}</span></div><div className="organism-meta">{item.region} · espécie {item.speciesId.slice(0, 12)}</div><div className="life-bars"><label>Energia <progress value={item.energy} max={100}/>{Math.round(item.energy)}%</label><label>Integridade <progress value={item.integrity} max={100}/>{Math.round(item.integrity)}%</label></div><small>Curiosidade {Math.round(item.curiosity)} · adaptação {item.fitness.toFixed(1)} · {Object.keys(item.genome).length} traços herdáveis</small><button className="brain-inspect" onClick={() => void inspectBrain(item.id)}>Investigar cérebro individual</button></article>)}</div></section>
      <aside className="life-side">
        <section className="panel"><div className="panel-head"><h2>Regiões</h2></div>{Object.entries(world?.resources ?? {}).map(([name, amount]) => <div className="resource-row" key={name}><span>{name}</span><progress value={amount} max={100}/><b>{Math.round(amount)}</b></div>)}</section>
        {selectedBrain && <section className="panel brain-observatory-panel"><div className="panel-head"><h2>Cérebro individual</h2><button onClick={() => setSelectedBrain(null)}>Fechar</button></div><small className="organism-meta">A memória é privada deste organismo e não é herdada geneticamente.</small><BrainObservatory brain={selectedBrain} onInspect={(cue) => void inspectBrain(selectedBrain.organismId, cue)}/></section>}
        <section className="panel"><div className="panel-head"><h2><Activity size={16}/> Eventos recentes</h2></div><div className="life-events">{(world?.events ?? []).slice(0, 12).map((event) => <div key={event.id}><b>{event.type}</b><span>{event.detail}</span></div>)}</div></section>
      </aside>
    </div>
  </div>;
}
function Metric({ label, value }: { label: string; value: string | number }) { return <article className="panel life-metric"><span>{label}</span><strong>{value}</strong></article>; }

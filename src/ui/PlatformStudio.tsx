import { useCallback, useEffect, useRef, useState } from "react";
import { Bot, Brain, CheckCircle2, CircleHelp, MessageSquare, RefreshCw, Send, ShieldCheck, Users } from "lucide-react";

type Agent = { id: string; name: string; kind: string; metadata: Record<string, string | number | boolean>; status: string };
type Workspace = { id: string; name: string; slug: string };
type Memory = { id: string; content: string; status: string; scope: string; kind: string; createdAt: string; ownerAgentId?: string };
type Turn = { agentId: string; agentName: string; role: string; content: string; memoryId?: string };
type Setup = { workspace: Workspace; orchestrator: Agent; agents: Agent[] };

export function PlatformStudio({ apiBase, operatorHeaders }: { apiBase: string; operatorHeaders: (json?: boolean) => Record<string, string> }) {
  const [setup, setSetup] = useState<Setup | null>(null);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [selectedAgent, setSelectedAgent] = useState("");
  const [memoryText, setMemoryText] = useState("");
  const [scope, setScope] = useState<"agent_private" | "workspace_shared">("agent_private");
  const [topic, setTopic] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [summary, setSummary] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const headersRef = useRef(operatorHeaders);
  headersRef.current = operatorHeaders;
  const headers = useCallback((json = false) => headersRef.current(json), []);
  const load = useCallback(async () => {
    setBusy(true); setError("");
    try {
      const response = await fetch(`${apiBase}/api/v1/bootstrap`, { headers: headers() });
      let data = await response.json();
      if (!response.ok) throw new Error(data.error || "Não foi possível iniciar o Studio.");
      if (data.needsBootstrap) {
        const bootstrap = await fetch(`${apiBase}/api/v1/bootstrap`, { method: "POST", headers: headers(true) });
        data = await bootstrap.json();
        if (!bootstrap.ok) throw new Error(data.error || "Não foi possível preparar o workspace inicial.");
      }
      setSetup(data);
      const first = data.agents.find((agent: Agent) => agent.kind !== "orchestrator");
      setSelectedAgent((current) => current || first?.id || "");
      const memoryResults = await Promise.all((data.agents as Agent[]).map(async (agent) => {
        const response = await fetch(`${apiBase}/api/v1/workspaces/${data.workspace.id}/memories?agentId=${agent.id}&includeCandidates=true&limit=60`, { headers: headers() });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || `Falha ao recuperar memórias de ${agent.name}.`);
        return result.memories ?? [];
      }));
      const uniqueMemories = new Map<string, Memory>();
      memoryResults.flat().forEach((memory: Memory) => uniqueMemories.set(memory.id, memory));
      setMemories([...uniqueMemories.values()].sort((left, right) => right.createdAt.localeCompare(left.createdAt)));
    } catch (e) { setError(e instanceof Error ? e.message : "Falha ao carregar Agents Studio."); }
    finally { setBusy(false); }
  }, [apiBase, headers]);

  useEffect(() => { void load(); }, [load]);

  // Atualiza a governança sem exigir F5 ou reexecutar o bootstrap.
  useEffect(() => {
    if (!setup?.workspace.id) return;
    let active = true;
    const refreshMemories = async () => {
      try {
        const results = await Promise.all(setup.agents.map(async (agent) => {
          const response = await fetch(`${apiBase}/api/v1/workspaces/${setup.workspace.id}/memories?agentId=${agent.id}&includeCandidates=true&limit=60`, { headers: headers() });
          if (!response.ok) return [];
          const data = await response.json();
          return (data.memories ?? []) as Memory[];
        }));
        if (!active) return;
        const unique = new Map<string, Memory>();
        results.flat().forEach((memory) => unique.set(memory.id, memory));
        setMemories([...unique.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt)));
      } catch { /* A próxima atualização periódica tentará novamente. */ }
    };
    void refreshMemories();
    const timer = window.setInterval(() => { void refreshMemories(); }, 2500);
    return () => { active = false; window.clearInterval(timer); };
  }, [apiBase, setup?.workspace.id, setup?.agents, headers]);

  async function teach() {
    if (!setup || !selectedAgent || !memoryText.trim()) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const response = await fetch(`${apiBase}/api/v1/workspaces/${setup.workspace.id}/memories`, {
        method: "POST", headers: headers(true),
        body: JSON.stringify({ agentId: selectedAgent, kind: "semantic", scope, content: memoryText.trim(), tags: ["studio"] }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Não foi possível salvar a memória.");
      setMemoryText(""); setNotice("Memória registrada como candidata. Ela ainda precisa de revisão.");
      await load();
    } catch (e) { setError(e instanceof Error ? e.message : "Falha ao ensinar memória."); }
    finally { setBusy(false); }
  }

  async function review(memory: Memory, status: "accepted" | "rejected") {
    if (!setup) return;
    setBusy(true); setError("");
    try {
      const response = await fetch(`${apiBase}/api/v1/workspaces/${setup.workspace.id}/memories/${memory.id}/review`, {
        method: "PATCH", headers: headers(true),
        body: JSON.stringify({ reviewerAgentId: setup.orchestrator.id, status }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Falha ao revisar memória.");
      setNotice(status === "accepted" ? "Conhecimento aprovado pelo Orchestrator." : "Memória rejeitada.");
      await load();
    } catch (e) { setError(e instanceof Error ? e.message : "Falha na revisão."); }
    finally { setBusy(false); }
  }

  async function deleteMemory(memory: Memory) {
    if (!setup) return;
    const ownerAgentId = memory.scope === "agent_private" ? memory.ownerAgentId : setup.orchestrator.id;
    if (!ownerAgentId) return;
    const owner = setup.agents.find((agent) => agent.id === ownerAgentId);
    const confirmed = window.confirm(`Apagar permanentemente esta memória de ${owner?.name ?? "agente"}? Esta ação não pode ser desfeita.\n\n${memory.content.slice(0, 180)}`);
    if (!confirmed) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const response = await fetch(`${apiBase}/api/v1/workspaces/${setup.workspace.id}/memories/${memory.id}`, {
        method: "DELETE", headers: headers(true), body: JSON.stringify({ agentId: ownerAgentId }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Não foi possível apagar a memória.");
      setMemories((items) => items.filter((item) => item.id !== memory.id));
      setNotice("Memória apagada permanentemente.");
    } catch (e) { setError(e instanceof Error ? e.message : "Falha ao apagar memória."); }
    finally { setBusy(false); }
  }

  async function startRoundtable() {
    if (!setup || !topic.trim()) return;
    setBusy(true); setError(""); setNotice(""); setTurns([]); setSummary("");
    try {
      const response = await fetch(`${apiBase}/api/v1/workspaces/${setup.workspace.id}/roundtable/stream`, {
        method: "POST", headers: headers(true), body: JSON.stringify({ prompt: topic.trim() }),
      });
      if (!response.ok || !response.body) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || "A mesa-redonda não pôde ser iniciada.");
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "";
      let completed = false;
      const appendTurn = (turn: Turn) => setTurns((items) => [...items.filter((item) => item.agentId !== turn.agentId), turn]);
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";
        for (const frame of frames) {
          let event = "";
          let payload = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            if (line.startsWith("data:")) payload += line.slice(5).trim();
          }
          if (!payload) continue;
          const data = JSON.parse(payload);
          if (event === "agent_start") {
            appendTurn({ agentId: data.agentId, agentName: data.agentName, role: data.role, content: "" });
          } else if (event === "token") {
            setTurns((items) => items.map((turn) => turn.agentId === data.agentId ? { ...turn, content: turn.content + data.token } : turn));
          } else if (event === "agent_complete") {
            appendTurn(data as Turn);
          } else if (event === "summary_token") {
            setSummary((value) => value + data.token);
          } else if (event === "complete") {
            completed = true;
            setTurns(data.turns ?? []);
            setSummary(data.summary ?? "");
            setNotice("Mesa-redonda concluída. As falas e a síntese foram registradas como memórias candidatas.");
          } else if (event === "stream_error") {
            throw new Error(data.error || "Falha durante a geração das falas.");
          }
        }
      }
      if (!completed) throw new Error("A conexão foi encerrada antes da conclusão da mesa-redonda.");
    } catch (e) { setError(e instanceof Error ? e.message : "Falha na conversa entre agentes."); }
    finally { setBusy(false); }
  }

  const members = setup?.agents.filter((agent) => agent.kind !== "orchestrator") ?? [];
  const pending = memories.filter((memory) => memory.status === "candidate");

  return <section className="platform-studio">
    <div className="platform-hero">
      <div><span className="eyebrow">NEURAL BRAIN · MULTI-AGENT MEMORY</span><h2>Agents Studio</h2><p>Um laboratório para ensinar, compartilhar, revisar e colocar agentes para conversar.</p></div>
      <button className="btn-secondary" onClick={() => void load()} disabled={busy}><RefreshCw size={14}/> Atualizar</button>
    </div>
    {error && <div className="error">{error}</div>}
    {notice && <div className="platform-notice"><CheckCircle2 size={15}/>{notice}</div>}
    {setup ? <>
      <div className="platform-summary">
        <div className="platform-workspace"><span className="eyebrow">WORKSPACE ATIVO</span><strong>{setup.workspace.name}</strong><small>{setup.workspace.slug}</small></div>
        <div className="platform-orchestrator"><ShieldCheck size={20}/><div><small>ORCHESTRATOR · REVISOR</small><strong>{setup.orchestrator.name}</strong><span>Coordena o grupo e aprova ou rejeita memórias.</span></div></div>
        <div className="platform-count"><Users size={18}/><strong>{members.length}/4</strong><small>Agentes ativos</small></div>
        <div className="platform-count"><Brain size={18}/><strong>{memories.length}</strong><small>Memórias recuperadas</small></div>
      </div>

      <div className="platform-grid">
        <div className="panel platform-panel">
          <div className="panel-head"><div><span className="eyebrow">EQUIPE</span><h2>Quatro agentes únicos</h2></div><span className="pill">COORDENADOS</span></div>
          <div className="agent-list">{members.map((agent) => <div className="agent-card" key={agent.id}>
            <div className="agent-avatar"><Bot size={18}/></div><div><strong>{agent.name}</strong><small>{String(agent.metadata.specialty ?? agent.kind)}</small><span>{String(agent.metadata.role ?? agent.kind)}</span></div><i className="agent-online"/>
          </div>)}</div>
          <div className="platform-hint"><CircleHelp size={14}/> Cada agente mantém memórias privadas e pode registrar memórias compartilhadas para o workspace.</div>
        </div>

        <div className="panel platform-panel">
          <div className="panel-head"><div><span className="eyebrow">MEMÓRIA</span><h2>Ensinar um agente</h2></div><Brain size={18}/></div>
          <label className="platform-field"><span>Quem vai aprender?</span><select value={selectedAgent} onChange={(e) => setSelectedAgent(e.target.value)}>{members.map((agent) => <option key={agent.id} value={agent.id}>{agent.name}</option>)}</select></label>
          <label className="platform-field"><span>Visibilidade</span><select value={scope} onChange={(e) => setScope(e.target.value as typeof scope)}><option value="agent_private">Privada — só este agente</option><option value="workspace_shared">Compartilhada — todos os agentes</option></select></label>
          <label className="platform-field"><span>O que ele deve aprender?</span><textarea value={memoryText} onChange={(e) => setMemoryText(e.target.value)} placeholder="Ex.: A Lua é um satélite natural da Terra." rows={4}/></label>
          <button className="platform-primary" onClick={() => void teach()} disabled={busy || !memoryText.trim() || !selectedAgent}><Brain size={15}/> Registrar memória</button>
        </div>
      </div>

      <div className="panel platform-panel roundtable-panel">
        <div className="panel-head"><div><span className="eyebrow">MULTI-AGENT · RODADA COORDENADA</span><h2>Colocar os quatro para conversar</h2></div><MessageSquare size={19}/></div>
        <p className="muted">O Orchestrator organiza a rodada. Pesquisador fala primeiro; Cético analisa; Estrategista propõe caminhos; Criativo acrescenta possibilidades. Cada agente recebe as falas anteriores.</p>
        <div className="roundtable-composer"><textarea rows={2} value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="Ex.: Como poderíamos ensinar o Neural Brain a compreender melhor o conceito de energia?"/><button className="platform-primary" onClick={() => void startRoundtable()} disabled={busy || !topic.trim()}><Send size={15}/> Iniciar conversa</button></div>
        {busy && <small className="muted">Os agentes estão respondendo em sequência. A fala aparece conforme os tokens chegam do Ollama.</small>}
        {turns.length > 0 && <div className="roundtable-transcript">{turns.map((turn, index) => <article className="agent-turn" key={turn.agentId}><div className="turn-heading"><span>{String(index + 1).padStart(2,"0")}</span><strong>{turn.agentName}</strong><small>{turn.role}</small></div><p>{turn.content || (busy ? "Pensando..." : "Sem conteúdo.")}</p><small className="candidate-label">{turn.content ? "Memória compartilhada · aguardando revisão" : "Gerando resposta em tempo real..."}</small></article>)}
          {summary && <article className="agent-turn orchestrator-summary"><div className="turn-heading"><ShieldCheck size={14}/><strong>Orchestrator · Síntese final</strong><small>coordenação</small></div><p>{summary}</p><small className="candidate-label">Síntese registrada como memória candidata</small></article>}
        </div>}
      </div>

      <div className="panel platform-panel">
        <div className="panel-head"><div><span className="eyebrow">GOVERNANÇA DO CONHECIMENTO</span><h2>Memórias e aprovação</h2></div><span className="pill">{pending.length} pendentes</span></div>
        {memories.length === 0 ? <p className="muted">Ainda não há memórias neste workspace. Ensine um agente ou inicie uma conversa.</p> :
          <div className="memory-list">{memories.map((memory) => {
            const owner = setup.agents.find((agent) => agent.id === memory.ownerAgentId);
            return <div className="memory-item" key={memory.id}><div className="memory-copy"><strong>{memory.content}</strong><small>{owner?.name ?? "Compartilhada"} · {memory.kind} · {memory.scope === "workspace_shared" ? "compartilhada" : "privada"} · {memory.status}</small></div>
              <div className="memory-actions">
                {memory.status === "candidate" && memory.scope === "workspace_shared" && <><button className="btn-secondary" onClick={() => void review(memory,"accepted")} disabled={busy}><CheckCircle2 size={13}/> Aprovar</button><button className="btn-danger" onClick={() => void review(memory,"rejected")} disabled={busy}>Rejeitar</button></>}
                <button className="btn-danger" onClick={() => void deleteMemory(memory)} disabled={busy} title="Apagar memória permanentemente">Apagar</button>
              </div>
            </div>;
          })}</div>}
      </div>
    </> : <div className="panel platform-panel"><p>Preparando workspace e equipe inicial...</p></div>}
  </section>;
}

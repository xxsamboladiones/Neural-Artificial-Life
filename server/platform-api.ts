import { Router, type Request, type Response, type NextFunction } from "express";
import type Database from "better-sqlite3";
import { SqlitePlatformRepositories } from "../src/adapters/storage/sqlite/platform-repositories.js";
import { PlatformMemoryService, type PlatformActor } from "../src/platform/application/platform-memory-service.js";
import type { Agent } from "../src/platform/domain/agent.js";
import type { AgentCredential } from "../src/platform/domain/credentials.js";
import type { MemoryKind, MemoryScope } from "../src/platform/domain/memory.js";
import { generateAgentReply, generateAgentReplyStream } from "./ollama.js";

type Principal = { type: "operator" } | { type: "agent"; agent: Agent; credential: AgentCredential };
function principal(req: Request): Principal | undefined {
  return (req as Request & { platformPrincipal?: Principal }).platformPrincipal;
}
function text(value: unknown, max = 160): string {
  return typeof value === "string" ? value.trim().slice(0, max) : "";
}
function stringList(value: unknown, max = 30): string[] {
  if (Array.isArray(value)) return value.map((item) => text(item, 80)).filter(Boolean).slice(0, max);
  if (typeof value === "string") return value.split(",").map((item) => item.trim()).filter(Boolean).slice(0, max);
  return [];
}
function sendError(res: Response, error: unknown) {
  const message = error instanceof Error ? error.message : "Falha na operação.";
  const status = /não encontrada|inexistente|não existe/i.test(message) ? 404
    : /permissão|sem acesso|membro|token|autenticação|credencial/i.test(message) ? 403 : 400;
  return res.status(status).json({ error: message });
}

export function createPlatformRouter(db: Database.Database) {
  const repositories = new SqlitePlatformRepositories(db);
  const service = new PlatformMemoryService(repositories);
  const router = Router();

  function isLoopback(req: Request): boolean {
    const ip = req.ip ?? req.socket.remoteAddress ?? "";
    return ip === "127.0.0.1" || ip === "::1" || ip === "::ffff:127.0.0.1";
  }

  async function platformAuthGuard(req: Request, res: Response, next: NextFunction) {
    const expected = process.env.NEURAL_BRAIN_API_TOKEN;
    const bearer = req.get("authorization")?.replace(/^Bearer\s+/i, "") ?? "";
    const agentHeader = req.get("x-neural-brain-agent-token") ?? "";
    const operatorHeader = req.get("x-neural-brain-token") ?? "";
    const attempted = Boolean(agentHeader || bearer || operatorHeader);
    try {
      if (agentHeader) {
        const auth = await service.authenticateAgentToken(agentHeader);
        if (!auth) return res.status(401).json({ error: "Credencial de agente inválida." });
        (req as Request & { platformPrincipal?: Principal }).platformPrincipal = { type: "agent", agent: auth.agent, credential: auth.credential };
        return next();
      }
      if (expected && operatorHeader === expected) {
        (req as Request & { platformPrincipal?: Principal }).platformPrincipal = { type: "operator" };
        return next();
      }
      if (expected && bearer === expected) {
        (req as Request & { platformPrincipal?: Principal }).platformPrincipal = { type: "operator" };
        return next();
      }
      if (bearer) {
        const auth = await service.authenticateAgentToken(bearer);
        if (auth) {
          (req as Request & { platformPrincipal?: Principal }).platformPrincipal = { type: "agent", agent: auth.agent, credential: auth.credential };
          return next();
        }
        return res.status(401).json({ error: "Credencial inválida." });
      }
      if (operatorHeader) return res.status(401).json({ error: "Token de operador inválido." });
      // Sem NEURAL_BRAIN_API_TOKEN configurado, o servidor local (loopback) opera
      // como operador confiável para não travar o Studio; agentes remotos devem
      // usar credenciais emitidas por POST /bootstrap ou /agents/:id/credentials.
      if (!expected && !attempted && isLoopback(req)) {
        (req as Request & { platformPrincipal?: Principal }).platformPrincipal = { type: "operator" };
        return next();
      }
      return res.status(401).json({ error: "Autenticação da plataforma necessária." });
    } catch (error) {
      return sendError(res, error);
    }
  }
  router.use(platformAuthGuard);

  function requireOperator(req: Request, res: Response): boolean {
    if (principal(req)?.type !== "operator") {
      res.status(403).json({ error: "Esta operação exige o token de operador." });
      return false;
    }
    return true;
  }

  async function isAdmin(req: Request, workspaceId: string): Promise<boolean> {
    const p = principal(req);
    if (!p) return false;
    if (p.type === "operator") return true;
    if (p.agent.workspaceId !== workspaceId) return false;
    const membership = await repositories.memberships.get(workspaceId, p.agent.id);
    return membership?.role === "owner" || membership?.role === "admin";
  }

  function actorParams(req: Request, res: Response, workspaceId: string, requestedAgentId?: string): PlatformActor | null {
    const p = principal(req);
    if (!p) { res.status(401).json({ error: "Autenticação da plataforma necessária." }); return null; }
    if (p.type === "agent") {
      if (p.agent.workspaceId !== workspaceId) { res.status(403).json({ error: "Agente não pertence a este workspace." }); return null; }
      if (requestedAgentId && requestedAgentId !== p.agent.id) { res.status(403).json({ error: "agentId não corresponde à credencial autenticada." }); return null; }
      return { workspaceId, agentId: p.agent.id };
    }
    if (!requestedAgentId) { res.status(400).json({ error: "agentId é obrigatório para o operador." }); return null; }
    return { workspaceId, agentId: requestedAgentId };
  }

  const defaultAgents = [
    { name: "Pesquisador", kind: "researcher" as const, role: "researcher", specialty: "Investiga o tema, organiza informações e apresenta explicações fundamentadas." },
    { name: "Cético", kind: "assistant" as const, role: "skeptic", specialty: "Questiona pressupostos, procura lacunas, contradições e evidências ausentes." },
    { name: "Estrategista", kind: "worker" as const, role: "strategist", specialty: "Transforma ideias em planos, etapas e decisões práticas." },
    { name: "Criativo", kind: "custom" as const, role: "creative", specialty: "Explora alternativas, analogias e possibilidades originais sem inventar fatos." },
  ];
  async function ensureDefaultWorkspace() {
    let workspace = await repositories.workspaces.getBySlug("neural-brain-lab");
    if (!workspace) workspace = await service.createWorkspace({
      id: crypto.randomUUID(), name: "Neural Brain Lab", slug: "neural-brain-lab",
      plan: "local", createdAt: new Date().toISOString(),
    });
    let agents = await repositories.agents.listByWorkspace(workspace.id);
    let orchestrator = agents.find((agent) => agent.kind === "orchestrator");
    if (!orchestrator) {
      orchestrator = await service.registerAgent({
        id: crypto.randomUUID(), workspaceId: workspace.id, name: "Orchestrator",
        kind: "orchestrator", metadata: { role: "orchestrator", specialty: "Coordena turnos, distribui contexto e revisa memórias compartilhadas." },
        createdAt: new Date().toISOString(),
      });
    }
    for (const definition of defaultAgents) {
      if (!agents.some((agent) => agent.metadata.role === definition.role)) {
        await service.registerAgent({
          id: crypto.randomUUID(), workspaceId: workspace.id, name: definition.name,
          kind: definition.kind, metadata: { role: definition.role, specialty: definition.specialty },
          createdAt: new Date().toISOString(),
        });
      }
    }
    agents = await repositories.agents.listByWorkspace(workspace.id);
    return { workspace, orchestrator, agents };
  }

  router.get("/bootstrap", async (req, res) => {
    if (!requireOperator(req, res)) return;
    try {
      const workspace = await repositories.workspaces.getBySlug("neural-brain-lab");
      if (!workspace) return res.json({ needsBootstrap: true });
      const agents = await repositories.agents.listByWorkspace(workspace.id);
      const orchestrator = agents.find((agent) => agent.kind === "orchestrator") ?? agents[0] ?? null;
      return res.json({ needsBootstrap: false, workspace, orchestrator, agents });
    } catch (error) { return sendError(res, error); }
  });

  router.post("/bootstrap", async (req, res) => {
    if (!requireOperator(req, res)) return;
    try {
      const setup = await ensureDefaultWorkspace();
      const existing = await repositories.credentials.listByWorkspace(setup.workspace.id);
      const hasCredential = new Set(existing.filter((credential) => !credential.revokedAt).map((credential) => credential.agentId));
      const issuedCredentials: Array<{ agentId: string; name: string; token: string; tokenPrefix: string }> = [];
      for (const agent of setup.agents) {
        if (hasCredential.has(agent.id)) continue;
        const issued = await service.issueWorkspaceAgentCredential(setup.workspace.id, agent.id);
        issuedCredentials.push({ agentId: agent.id, name: agent.name, token: issued.token, tokenPrefix: issued.credential.tokenPrefix });
      }
      return res.json({ needsBootstrap: false, ...setup, issuedCredentials });
    } catch (error) { return sendError(res, error); }
  });

  const roundtableHits = new Map<string, number[]>();
  router.post("/workspaces/:workspaceId/roundtable", async (req, res) => {
    if (!requireOperator(req, res)) return;
    const workspaceId = text(req.params.workspaceId, 100);
    const prompt = text(req.body?.prompt, 4000);
    if (!prompt) return res.status(400).json({ error: "Escreva um tema para a conversa." });
    const key = `${workspaceId}:${req.ip ?? "local"}`;
    const now = Date.now();
    const hits = (roundtableHits.get(key) ?? []).filter((time) => now - time < 60_000);
    if (hits.length >= 6) return res.status(429).json({ error: "Limite de mesas-redondas por minuto atingido." });
    hits.push(now); roundtableHits.set(key, hits);
    try {
      const setup = await ensureDefaultWorkspace();
      if (setup.workspace.id !== workspaceId) return res.status(404).json({ error: "Workspace não encontrado." });
      const agents = defaultAgents.map((definition) => setup.agents.find((agent) => agent.metadata.role === definition.role)).filter((agent): agent is Agent => Boolean(agent));
      if (agents.length !== 4) return res.status(409).json({ error: "O grupo precisa ter quatro agentes ativos." });
      const transcript: Array<{ agentId: string; agentName: string; role: string; content: string; memoryId?: string }> = [];
      for (const agent of agents) {
        const role = String(agent.metadata.role ?? "assistant");
        const specialty = String(agent.metadata.specialty ?? "Contribua com uma perspectiva útil.");
        const recalled = await service.recall({ workspaceId, agentId: agent.id }, { text: prompt, includeCandidates: true, limit: 8 });
        const memoryContext = recalled.map((memory) => ({
          agentName: `Memória Neural Brain [${memory.status}; ${memory.scope}; ${memory.kind}]`,
          content: memory.content,
        }));
        const content = await generateAgentReply({
          name: agent.name, role, specialty, prompt,
          previousTurns: [...memoryContext, ...transcript.map(({ agentName, content }) => ({ agentName, content }))],
        });
        const memory = await service.remember({ workspaceId, agentId: agent.id }, {
          kind: "episodic", scope: "workspace_shared", content: `Tema: ${prompt}\n${agent.name}: ${content}`, tags: ["mesa-redonda", role],
          metadata: { source: "model_output" },
        });
        transcript.push({ agentId: agent.id, agentName: agent.name, role, content, memoryId: memory.id });
      }
      const orchestratorMemories = await service.recall({ workspaceId, agentId: setup.orchestrator.id }, { text: prompt, includeCandidates: true, limit: 12 });
      const summary = await generateAgentReply({
        name: setup.orchestrator.name,
        role: "orchestrator",
        specialty: "Coordena a mesa-redonda. Compare as quatro perspectivas, destaque convergências e divergências, registre perguntas em aberto e produza uma síntese equilibrada sem inventar consenso. Considere as memórias recuperadas como alegações com proveniência e status, não como fatos garantidos.",
        prompt,
        previousTurns: [
          ...orchestratorMemories.map((memory) => ({ agentName: `Memória Neural Brain [${memory.status}; ${memory.scope}; ${memory.kind}]`, content: memory.content })),
          ...transcript.map(({ agentName, content }) => ({ agentName, content })),
        ],
      });
      const summaryMemory = await service.remember({ workspaceId, agentId: setup.orchestrator.id }, {
        kind: "episodic", scope: "workspace_shared", content: `Síntese do Orchestrator sobre: ${prompt}\n${summary}`, tags: ["mesa-redonda", "sintese", "orchestrator"],
        metadata: { source: "model_output" },
      });
      return res.json({ prompt, orchestrator: setup.orchestrator, turns: transcript, summary, summaryMemoryId: summaryMemory.id, status: "candidate_memories" });
    } catch (error) { return sendError(res, error); }
  });



  router.post("/workspaces/:workspaceId/roundtable/stream", async (req, res) => {
    if (!requireOperator(req, res)) return;
    const workspaceId = text(req.params.workspaceId, 100);
    const prompt = text(req.body?.prompt, 4000);
    if (!prompt) return res.status(400).json({ error: "Escreva um tema para a conversa." });
    const key = `${workspaceId}:${req.ip ?? "local"}`;
    const now = Date.now();
    const hits = (roundtableHits.get(key) ?? []).filter((time) => now - time < 60_000);
    if (hits.length >= 6) return res.status(429).json({ error: "Limite de mesas-redondas por minuto atingido." });
    hits.push(now); roundtableHits.set(key, hits);

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();
    const send = (event: string, data: unknown) => {
      if (!res.writableEnded) res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };
    const abort = new AbortController();
    res.on("close", () => { if (!res.writableEnded) abort.abort(); });
    try {
      const setup = await ensureDefaultWorkspace();
      if (setup.workspace.id !== workspaceId) throw new Error("Workspace não encontrado.");
      const agents = defaultAgents.map((definition) => setup.agents.find((agent) => agent.metadata.role === definition.role)).filter((agent): agent is Agent => Boolean(agent));
      if (agents.length !== 4) throw new Error("O grupo precisa ter quatro agentes ativos.");
      const transcript: Array<{ agentId: string; agentName: string; role: string; content: string; memoryId?: string }> = [];
      for (let index = 0; index < agents.length; index++) {
        if (abort.signal.aborted) return;
        const agent = agents[index];
        const role = String(agent.metadata.role ?? "assistant");
        const specialty = String(agent.metadata.specialty ?? "Contribua com uma perspectiva útil.");
        send("agent_start", { agentId: agent.id, agentName: agent.name, role, index });
        const recalled = await service.recall({ workspaceId, agentId: agent.id }, { text: prompt, includeCandidates: true, limit: 8 });
        const memoryContext = recalled.map((memory) => ({
          agentName: `Memória Neural Brain [${memory.status}; ${memory.scope}; ${memory.kind}]`,
          content: memory.content,
        }));
        const content = await generateAgentReplyStream({
          name: agent.name, role, specialty, prompt,
          previousTurns: [...memoryContext, ...transcript.map(({ agentName, content }) => ({ agentName, content }))],
          signal: abort.signal,
          onToken: (token) => send("token", { agentId: agent.id, token }),
        });
        if (abort.signal.aborted) return;
        const memory = await service.remember({ workspaceId, agentId: agent.id }, {
          kind: "episodic", scope: "workspace_shared", content: `Tema: ${prompt}\n${agent.name}: ${content}`,
          tags: ["mesa-redonda", role], metadata: { source: "model_output" },
        });
        const turn = { agentId: agent.id, agentName: agent.name, role, content, memoryId: memory.id };
        transcript.push(turn);
        send("agent_complete", turn);
      }
      if (abort.signal.aborted) return;
      send("agent_start", { agentId: setup.orchestrator.id, agentName: setup.orchestrator.name, role: "orchestrator", index: agents.length });
      const orchestratorMemories = await service.recall({ workspaceId, agentId: setup.orchestrator.id }, { text: prompt, includeCandidates: true, limit: 12 });
      const summary = await generateAgentReplyStream({
        name: setup.orchestrator.name, role: "orchestrator",
        specialty: "Coordena a mesa-redonda. Compare as quatro perspectivas, destaque convergências e divergências, registre perguntas em aberto e produza uma síntese equilibrada sem inventar consenso. Considere as memórias recuperadas como alegações com proveniência e status, não como fatos garantidos.",
        prompt, signal: abort.signal,
        previousTurns: [
          ...orchestratorMemories.map((memory) => ({ agentName: `Memória Neural Brain [${memory.status}; ${memory.scope}; ${memory.kind}]`, content: memory.content })),
          ...transcript.map(({ agentName, content }) => ({ agentName, content })),
        ],
        onToken: (token) => send("summary_token", { token }),
      });
      if (abort.signal.aborted) return;
      const summaryMemory = await service.remember({ workspaceId, agentId: setup.orchestrator.id }, {
        kind: "episodic", scope: "workspace_shared", content: `Síntese do Orchestrator sobre: ${prompt}\n${summary}`,
        tags: ["mesa-redonda", "sintese", "orchestrator"], metadata: { source: "model_output" },
      });
      send("complete", { prompt, turns: transcript, summary, summaryMemoryId: summaryMemory.id, status: "candidate_memories" });
      res.end();
    } catch (error) {
      send("stream_error", { error: error instanceof Error ? error.message : "Falha na mesa-redonda." });
      res.end();
    }
  });

  router.post("/workspaces", async (req, res) => {
    if (!requireOperator(req, res)) return;
    try {
      const name = text(req.body?.name, 100);
      const slug = text(req.body?.slug, 80).toLowerCase();
      if (!name || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) return res.status(400).json({ error: "Informe name e slug válidos." });
      const workspace = await service.createWorkspace({ id: crypto.randomUUID(), name, slug, plan: "local", createdAt: new Date().toISOString() });
      return res.status(201).json(workspace);
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/agents", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      if (!(await isAdmin(req, workspaceId))) return res.status(403).json({ error: "Somente owner/admin pode registrar agentes." });
      const name = text(req.body?.name, 100);
      const kind = ["assistant", "researcher", "worker", "orchestrator", "custom"].includes(req.body?.kind) ? req.body.kind : "custom";
      if (!name) return res.status(400).json({ error: "Informe o nome do agente." });
      const agent = await service.registerAgent({ id: crypto.randomUUID(), workspaceId, name, kind, metadata: {}, createdAt: new Date().toISOString() });
      const issued = await service.issueWorkspaceAgentCredential(workspaceId, agent.id);
      return res.status(201).json({ agent, credential: { ...issued.credential, token: issued.token } });
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/agents/:agentId/credentials", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const agentId = text(req.params.agentId, 100);
      if (!(await isAdmin(req, workspaceId))) return res.status(403).json({ error: "Somente owner/admin pode emitir credenciais." });
      const issued = await service.issueWorkspaceAgentCredential(workspaceId, agentId);
      return res.status(201).json({ credential: { ...issued.credential, token: issued.token } });
    } catch (error) { return sendError(res, error); }
  });

  router.get("/workspaces/:workspaceId/agents", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const p = principal(req);
      if (p?.type === "agent" && p.agent.workspaceId !== workspaceId) return res.status(403).json({ error: "Agente não pertence a este workspace." });
      const agents = await repositories.agents.listByWorkspace(workspaceId);
      return res.json({ agents });
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/evidence", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.agentId, 100));
      if (!actor) return;
      const sourceType = text(req.body?.sourceType, 40) as never;
      const evidence = await service.recordEvidence(actor, {
        sourceType,
        sourceId: req.body?.sourceId,
        excerpt: req.body?.excerpt,
        sourceUri: req.body?.sourceUri,
        observedAt: req.body?.observedAt,
        reliability: req.body?.reliability,
        metadata: req.body?.metadata,
      });
      return res.status(201).json(evidence);
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/memories", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.agentId, 100));
      if (!actor) return;
      const kind = (["semantic", "episodic", "procedural", "associative"] as MemoryKind[]).includes(req.body?.kind) ? req.body.kind as MemoryKind : "semantic";
      const scope = req.body?.scope === "workspace_shared" ? "workspace_shared" : "agent_private";
      const memory = await service.remember(actor, {
        kind, scope, content: req.body?.content,
        contentType: req.body?.contentType === "json" ? "json" : "text",
        tags: stringList(req.body?.tags),
        evidenceIds: stringList(req.body?.evidenceIds, 30),
        metadata: req.body?.metadata,
      });
      return res.status(201).json(memory);
    } catch (error) { return sendError(res, error); }
  });

  router.get("/workspaces/:workspaceId/memories", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.query.agentId, 100));
      if (!actor) return;
      const memories = await service.recall(actor, {
        text: text(req.query.q, 200),
        includeCandidates: req.query.includeCandidates === "true",
        limit: Number(req.query.limit) || 20,
        before: text(req.query.before, 80) || undefined,
        tags: stringList(req.query.tags),
        kinds: stringList(req.query.kinds, 10) as MemoryKind[],
        scopes: stringList(req.query.scopes, 5) as MemoryScope[],
      });
      return res.json({ memories, count: memories.length });
    } catch (error) { return sendError(res, error); }
  });

  router.get("/workspaces/:workspaceId/memories/:memoryId/relations", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.query.agentId, 100));
      if (!actor) return;
      return res.json({ relations: await service.listRelations(actor, text(req.params.memoryId, 100)) });
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/memories/:memoryId/relations", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.agentId, 100));
      if (!actor) return;
      const relation = await service.relate(actor, {
        sourceMemoryId: text(req.params.memoryId, 100),
        targetMemoryId: text(req.body?.targetMemoryId, 100),
        relationType: text(req.body?.relationType, 80),
        evidenceIds: stringList(req.body?.evidenceIds, 30),
      });
      return res.status(201).json(relation);
    } catch (error) { return sendError(res, error); }
  });

  router.post("/workspaces/:workspaceId/memories/:memoryId/evidence", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.agentId, 100));
      if (!actor) return;
      const memory = await service.attachEvidence(actor, text(req.params.memoryId, 100), text(req.body?.evidenceId, 100));
      return res.json(memory);
    } catch (error) { return sendError(res, error); }
  });

  router.get("/workspaces/:workspaceId/memories/:memoryId/events", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.query.agentId, 100));
      if (!actor) return;
      return res.json({ events: await service.memoryEvents(actor, text(req.params.memoryId, 100)) });
    } catch (error) { return sendError(res, error); }
  });

  router.patch("/workspaces/:workspaceId/memories/:memoryId/review", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.reviewerAgentId, 100));
      if (!actor) return;
      const memory = await service.evaluate(actor, text(req.params.memoryId, 100), {
        status: req.body?.status === "rejected" ? "rejected" : "accepted",
      });
      return res.json(memory);
    } catch (error) { return sendError(res, error); }
  });

  router.delete("/workspaces/:workspaceId/memories/:memoryId", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      const actor = actorParams(req, res, workspaceId, text(req.body?.agentId, 100));
      if (!actor) return;
      await service.deleteMemory(actor, text(req.params.memoryId, 100));
      return res.json({ deleted: true, memoryId: text(req.params.memoryId, 100) });
    } catch (error) { return sendError(res, error); }
  });

  router.get("/workspaces/:workspaceId/audit-events", async (req, res) => {
    try {
      const workspaceId = text(req.params.workspaceId, 100);
      if (!(await isAdmin(req, workspaceId))) return res.status(403).json({ error: "Somente owner/admin pode listar auditoria." });
      return res.json({ events: await repositories.audit.list(workspaceId, Number(req.query.limit) || 100) });
    } catch (error) { return sendError(res, error); }
  });

  return router;
}

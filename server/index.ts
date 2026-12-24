import express from "express";
import cors from "cors";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createConcurrencyLimiter, createRateLimiter } from "./request-guards.js";
import { runDeduplicated } from "./in-flight.js";
import { NeuralBrain } from "../src/core/brain.js";
import {
  ACTIVATION_TYPES,
  computeAssociativeMetrics,
  evaluateMaskedRecovery,
  Perceptron,
  SigmoidPerceptron,
  buildFeedforwardNetwork,
  forwardDAG,
  runExperimentStep,
  trainNetwork,
  type ActivationType,
  type LossType,
  type Neuron,
  type Synapse,
  recordSynapseChange,
  type PerceptronActivation,
  MultilayerNetwork,
  findNeuronByLabel,
} from "../src/core/neural-core/index.js";
import { getDefaultStore } from "./store.js";
import { createPlatformRouter } from "./platform-api.js";
import {
  buildPromptContext,
  maybeUpdateConversationSummary,
  retrieveEpisodicContext,
} from "./context-retrieval.js";
import {
  checkOllamaHealth,
  extractConcepts,
  extractEntities,
  extractRelations,
  fallbackConceptsFromText,
  generateReply,
} from "./ollama.js";
import { isKnowledgeQuestion, shouldLearnFromMessage } from "./answer-policy.js";
import {
  auditNetwork,
  deriveRecoveryCases,
  previewSafePruning,
  type MaskedRecoveryCase,
} from "../src/core/neural-core/research-council.js";
import {
  createDiscoveryDemoDataset,
  discoverConceptRules,
} from "../src/core/neural-core/discovery-lab.js";
import { advanceWorld, createWorld, setWorldRunning, setWorldSpeed, type LifeWorld } from "../src/simulation/life-world.js";
import { OrganismBrainAdapter } from "../src/life/organism-brain-adapter.js";

export const app = express();
const allowedOrigins = new Set([
  "http://localhost:5173",
  "http://127.0.0.1:5173",
  "http://localhost:3001",
  "http://127.0.0.1:3001",
  ...(process.env.NEURAL_BRAIN_FRONTEND_ORIGIN
    ? [process.env.NEURAL_BRAIN_FRONTEND_ORIGIN]
    : []),
]);

function isLocalHostname(hostname: string): boolean {
  const value = hostname.toLowerCase().replace(/^\[|\]$/g, "");
  return value === "localhost" || value === "::1" || /^127(?:\.\d{1,3}){3}$/.test(value);
}

app.use((req, res, next) => {
  const origin = req.get("origin");
  if (origin) {
    let explicitlyAllowed = allowedOrigins.has(origin);
    if (!explicitlyAllowed) {
      try {
        const parsedOrigin = new URL(origin);
        const requestHost = (req.get("host") || "").toLowerCase();
        const sameLocalOrigin = parsedOrigin.protocol === "http:" &&
          isLocalHostname(parsedOrigin.hostname) && parsedOrigin.host.toLowerCase() === requestHost;
        const localViteOrigin = parsedOrigin.protocol === "http:" &&
          isLocalHostname(parsedOrigin.hostname) && parsedOrigin.port === "5173";
        explicitlyAllowed = sameLocalOrigin || localViteOrigin;
      } catch {
        explicitlyAllowed = false;
      }
    }
    if (!explicitlyAllowed) {
      return res.status(403).json({ error: "Origem não permitida pela API local." });
    }
  }
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "no-referrer");
  res.setHeader("Cache-Control", "no-store");
  return next();
});
// A verificação de origem acima ocorre antes do CORS e só permite origens locais aprovadas.
app.use(cors({
  origin: true,
  methods: ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
  allowedHeaders: ["Content-Type", "Authorization", "x-neural-brain-token"],
  maxAge: 600,
}));
app.use(express.json({ limit: "256kb", strict: true }));
app.use("/api", createRateLimiter({ windowMs: 60_000, max: 120 }));
const expensiveRateLimit = createRateLimiter({
  windowMs: 60_000,
  max: 6,
  message: "Limite de operações pesadas atingido; aguarde antes de tentar novamente.",
});
const expensiveConcurrency = createConcurrencyLimiter(2);
const chatRateLimit = createRateLimiter({
  windowMs: 60_000,
  max: 30,
  message: "Limite de conversas por minuto atingido. Aguarde antes de enviar outra mensagem.",
});
const chatConcurrency = createConcurrencyLimiter(2);

// Endpoints operacionais podem exigir um token local quando NEURAL_BRAIN_API_TOKEN
// está definido. O chat continua aberto porque é a interface do produto local.
function operatorGuard(req: express.Request, res: express.Response, next: express.NextFunction) {
  const token = process.env.NEURAL_BRAIN_API_TOKEN;
  if (!token) return next();
  const provided = req.get("authorization")?.replace(/^Bearer\s+/i, "") ??
    req.get("x-neural-brain-token") ?? "";
  if (provided !== token) {
    return res.status(401).json({ error: "Token de operação inválido ou ausente." });
  }
  return next();
}

function boundedNumber(value: unknown, fallback: number, min: number, max: number): number {
  const parsed = value === undefined || value === null ? fallback : Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function optionalBoundedNumber(value: unknown, min: number, max: number): number | null | undefined {
  if (value === undefined) return undefined;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return null;
  return Math.min(max, Math.max(min, parsed));
}

const store = getDefaultStore();
const loadedBrainState = store.loadState();
const brain = new NeuralBrain(loadedBrainState);
let lifeWorld = store.getAppState<LifeWorld>("artificial-life-world") ?? createWorld();
for (const organism of lifeWorld.organisms) organism.brainReference ??= `organism-brain:${organism.id}`;
store.setAppState("artificial-life-world", lifeWorld);
const organismBrains = new Map<string, OrganismBrainAdapter>();
function getOrganismBrain(organismId: string): OrganismBrainAdapter {
  let adapter = organismBrains.get(organismId);
  if (!adapter) {
    adapter = new OrganismBrainAdapter(organismId, store.getAppState(`organism-brain:${organismId}`) ?? undefined);
    organismBrains.set(organismId, adapter);
  }
  return adapter;
}
function recordLifeExperience(event: LifeWorld["events"][number]) {
  const organism = lifeWorld.organisms.find((candidate) => candidate.id === event.organismId);
  if (!organism) return;
  const concepts = ["life", event.type, organism.region.toLowerCase(), event.type === "explore" ? "discovery" : event.type === "rest" ? "recovery" : "change"];
  const adapter = getOrganismBrain(organism.id);
  adapter.experience(`${organism.name}: ${event.detail}`, concepts);
  store.setAppState(organism.brainReference, adapter.snapshot());
}
function recordCurrentTickExperiences() {
  for (const event of lifeWorld.events.filter((item) => item.tick === lifeWorld.tick && ["explore", "rest"].includes(item.type))) recordLifeExperience(event);
}
let lifeTimer: ReturnType<typeof setInterval> | null = null;
function persistLifeWorld() { store.setAppState("artificial-life-world", lifeWorld); }
function scheduleLifeWorld() {
  if (lifeTimer) clearInterval(lifeTimer);
  lifeTimer = lifeWorld.running ? setInterval(() => {
    lifeWorld = advanceWorld(lifeWorld);
    recordCurrentTickExperiences();
    persistLifeWorld();
  }, lifeWorld.speedMs) : null;
}
scheduleLifeWorld();
// Platform API v1 persists agent memories separately from the shared Neural Core graph.
app.use("/api/v1", createPlatformRouter(store.db));
const removedInvalidNeurons = loadedBrainState.neurons.length - brain.state.neurons.length;
const removedDanglingSynapses = loadedBrainState.synapses.length - brain.state.synapses.length;
if (removedInvalidNeurons > 0 || removedDanglingSynapses > 0) {
  store.saveState(brain.state);
  console.warn(
    `[NEURAL] Higiene da memória: ${removedInvalidNeurons} neurônios conceituais inválidos e ${removedDanglingSynapses} sinapses órfãs removidos.`
  );
}
let lastProcessingMs = 0;
const inFlightChats = new Map<string, Promise<unknown>>();

type SupervisedTrainingReport = {
  training: { epochsRun: number; converged: boolean; finalLoss: number };
  validation: { averageLoss: number; accuracy: number; predictions: number[][] };
  approved: boolean;
  autoApplied: boolean;
  candidateAvailable: boolean;
  active: boolean;
  criteria: { minAccuracy: number; maxValidationLoss: number };
};

// Modelo supervisionado experimental fica isolado da memória associativa do NeuralBrain.
let supervisedCandidate: { network: MultilayerNetwork; report: SupervisedTrainingReport } | null = null;
let activeSupervisedNetwork: MultilayerNetwork | null = null;
let previousSupervisedNetwork: MultilayerNetwork | null = null;

interface NetworkSnapshot {
  layerSizes: number[];
  activations: ActivationType[];
  neurons: Neuron[];
  synapses: Synapse[];
  inputIds: string[];
  outputIds: string[];
}

interface PersistedSupervisedState {
  candidate: { network: NetworkSnapshot; report: SupervisedTrainingReport } | null;
  active: NetworkSnapshot | null;
  previous: NetworkSnapshot | null;
}

function snapshotNetwork(network: MultilayerNetwork | null): NetworkSnapshot | null {
  if (!network) return null;
  return {
    layerSizes: [...network.layerSizes],
    activations: network.layerSizes.map((_, layer) =>
      network.neurons.find((neuron) => neuron.layer === layer)?.activationFn ?? "sigmoid"
    ),
    neurons: network.neurons.map((neuron) => ({
      ...neuron,
      activationHistory: [...(neuron.activationHistory ?? [])],
      learningHistory: [...(neuron.learningHistory ?? [])],
    })),
    synapses: network.synapses.map((synapse) => ({
      ...synapse,
      changeHistory: [...synapse.changeHistory],
      knowledgeEvidence: [...(synapse.knowledgeEvidence ?? [])],
    })),
    inputIds: [...network.inputIds],
    outputIds: [...network.outputIds],
  };
}

function restoreNetwork(snapshot: NetworkSnapshot | null): MultilayerNetwork | null {
  if (!snapshot || !Array.isArray(snapshot.layerSizes) ||
      snapshot.layerSizes.length < 2 || !Array.isArray(snapshot.neurons) ||
      !Array.isArray(snapshot.synapses) || !Array.isArray(snapshot.inputIds) ||
      !Array.isArray(snapshot.outputIds)) return null;
  try {
    const network = new MultilayerNetwork(snapshot.layerSizes, snapshot.activations);
    network.neurons.splice(0, network.neurons.length, ...snapshot.neurons);
    network.synapses.splice(0, network.synapses.length, ...snapshot.synapses);
    network.inputIds.splice(0, network.inputIds.length, ...snapshot.inputIds);
    network.outputIds.splice(0, network.outputIds.length, ...snapshot.outputIds);
    return network;
  } catch (error) {
    console.error("[SUPERVISED] Não foi possível restaurar um snapshot salvo.", error);
    return null;
  }
}

function persistSupervisedState(): void {
  const persisted: PersistedSupervisedState = {
    candidate: supervisedCandidate
      ? { network: snapshotNetwork(supervisedCandidate.network)!, report: supervisedCandidate.report }
      : null,
    active: snapshotNetwork(activeSupervisedNetwork),
    previous: snapshotNetwork(previousSupervisedNetwork),
  };
  store.setAppState("supervised-models", persisted);
}

const savedSupervisedState = store.getAppState<PersistedSupervisedState>("supervised-models");
if (savedSupervisedState) {
  const candidateNetwork = restoreNetwork(savedSupervisedState.candidate?.network ?? null);
  supervisedCandidate = candidateNetwork && savedSupervisedState.candidate
    ? { network: candidateNetwork, report: savedSupervisedState.candidate.report }
    : null;
  activeSupervisedNetwork = restoreNetwork(savedSupervisedState.active);
  previousSupervisedNetwork = restoreNetwork(savedSupervisedState.previous);
}

function persist() {
  store.saveState(brain.state, { pruneWeakThreshold: 0.004 });
}

function getExtendedStats() {
  const memMB = Number((process.memoryUsage().rss / (1024 * 1024)).toFixed(1));
  return {
    ...brain.stats(),
    memoryMB: memMB,
    lastProcessingMs,
    associativeMetricsScope: "in_sample_training_diagnostic",
  };
}

app.get("/api/health", async (_req, res) => {
  const ollama = await checkOllamaHealth();
  res.json({
    ok: true,
    schemaVersion: store.getSchemaVersion(),
    ollama: ollama.url,
    ollamaModel: ollama.model,
    ollamaReachable: ollama.reachable,
  });
});

app.get("/api/state", (_req, res) => {
  // O dashboard não precisa serializar experiências e históricos integrais a cada polling.
  res.json({
    neurons: brain.state.neurons.map((neuron) => ({
      ...neuron,
      activationHistory: (neuron.activationHistory ?? []).slice(0, 10),
      learningHistory: (neuron.learningHistory ?? []).slice(0, 10),
    })),
    synapses: brain.state.synapses.map((synapse) => {
      const { knowledgeEvidence: _knowledgeEvidence, ...displaySynapse } = synapse;
      return {
        ...displaySynapse,
        changeHistory: synapse.changeHistory.slice(0, 10),
      };
    }),
    lossHistory: brain.state.lossHistory.slice(0, 300),
    evaluations: brain.state.evaluations.slice(0, 200),
    config: brain.state.config,
    stats: getExtendedStats(),
  });
});

app.get("/api/life/world", (_req, res) => res.json(lifeWorld));
app.get("/api/life/organisms/:id/brain", (req, res) => {
  const organism = lifeWorld.organisms.find((item) => item.id === req.params.id);
  if (!organism) return res.status(404).json({ error: "Organismo não encontrado." });
  const adapter = getOrganismBrain(organism.id);
  const cues = typeof req.query.cues === "string"
    ? req.query.cues.split(",").map((item) => item.trim()).filter(Boolean).slice(0, 8)
    : [];
  return res.json({
    organismId: organism.id,
    organismName: organism.name,
    brainReference: organism.brainReference,
    ...adapter.inspect(cues),
    recalled: cues.length ? adapter.recall(cues) : [],
  });
});
app.post("/api/life/start", operatorGuard, (_req, res) => {
  lifeWorld = setWorldRunning(lifeWorld, true);
  persistLifeWorld(); scheduleLifeWorld();
  res.json(lifeWorld);
});
app.post("/api/life/pause", operatorGuard, (_req, res) => {
  lifeWorld = setWorldRunning(lifeWorld, false);
  persistLifeWorld(); scheduleLifeWorld();
  res.json(lifeWorld);
});
app.post("/api/life/step", operatorGuard, (req, res) => {
  const count = Math.max(1, Math.min(100, Math.round(Number(req.body?.count) || 1)));
  for (let index = 0; index < count; index++) { lifeWorld = advanceWorld(lifeWorld); recordCurrentTickExperiences(); }
  persistLifeWorld();
  res.json(lifeWorld);
});
app.patch("/api/life/speed", operatorGuard, (req, res) => {
  lifeWorld = setWorldSpeed(lifeWorld, Number(req.body?.speedMs));
  persistLifeWorld(); scheduleLifeWorld();
  res.json(lifeWorld);
});

/**
 * Neural Observer: grafo operacional com proveniência de cada sinapse.
 * Conexões anteriores à instrumentação são explicitamente marcadas como desconhecidas.
 */
app.get("/api/observer/graph", (_req, res) => {
  const neuronById = new Map(brain.state.neurons.map((neuron) => [neuron.id, neuron]));
  const nodes = brain.state.neurons.map((neuron) => ({
    id: neuron.id,
    label: neuron.label,
    kind: neuron.kind,
    layer: neuron.layer,
    activation: neuron.activation,
    importance: neuron.importance,
  }));
  const edges = brain.state.synapses.flatMap((synapse) => {
    const source = neuronById.get(synapse.source_id);
    const target = neuronById.get(synapse.target_id);
    if (!source || !target) return [];
    const creation = synapse.changeHistory.find((entry) => entry.reason.startsWith("created:"));
    return [{
      id: synapse.id,
      source: synapse.source_id,
      target: synapse.target_id,
      sourceLabel: source.label,
      targetLabel: target.label,
      weight: synapse.weight,
      uses: synapse.uses,
      createdAt: creation?.timestamp ?? synapse.created_at,
      origin: creation?.originType ?? "unknown",
      originKnown: Boolean(creation),
      originReason: creation?.reason ?? null,
      actor: creation?.actor ?? null,
      sourceExperienceId: creation?.sourceExperienceId ?? null,
      evidenceText: creation?.evidenceText ?? null,
      evidenceSource: creation?.evidenceSource ?? null,
      relationType: creation?.relationType ?? null,
      history: synapse.changeHistory.map((entry) => ({ ...entry })),
    }];
  });
  return res.json({
    nodes,
    edges,
    provenance: {
      knownOrigins: edges.filter((edge) => edge.originKnown).length,
      unknownOrigins: edges.filter((edge) => !edge.originKnown).length,
      policy: "unknown_origin_is_not_inferred",
    },
  });
});

/** Detalhe de uma sinapse e sua trilha de alterações, sem inferir origem ausente. */
app.get("/api/observer/synapses/:id", (req, res) => {
  const synapse = brain.state.synapses.find((item) => item.id === String(req.params.id));
  if (!synapse) return res.status(404).json({ error: "Sinapse não encontrada." });
  const creation = synapse.changeHistory.find((entry) => entry.reason.startsWith("created:"));
  return res.json({
    synapse,
    provenance: {
      known: Boolean(creation),
      origin: creation?.originType ?? "unknown",
      reason: creation?.reason ?? null,
      actor: creation?.actor ?? null,
      sourceExperienceId: creation?.sourceExperienceId ?? null,
      evidenceText: creation?.evidenceText ?? null,
      evidenceSource: creation?.evidenceSource ?? null,
      relationType: creation?.relationType ?? null,
    },
    history: synapse.changeHistory,
  });
});

/** Visão tipada da memória relacional (átomos e relações com evidência explícita). */
app.get("/api/knowledge/graph", (_req, res) => {
  const graph = brain.knowledgeGraph();
  return res.json({
    ...graph,
    stats: {
      atoms: graph.atoms.length,
      typedRelations: graph.links.length,
    },
  });
});

/** Consulta fatos tipados com filtros opcionais e proveniência de experiência. */
app.get("/api/knowledge/query", (req, res) => {
  const minEvidence = boundedNumber(req.query.minEvidence, 1, 1, 500);
  const limit = Math.round(boundedNumber(req.query.limit, 100, 1, 500));
  const term = (value: unknown) => value === undefined
    ? undefined
    : String(value).trim().slice(0, 80);
  const facts = brain.queryKnowledge({
    subject: term(req.query.subject),
    relation: term(req.query.relation),
    object: term(req.query.object),
    minEvidence: Math.round(minEvidence),
  }, limit);
  return res.json({ facts, count: facts.length, source: "neural_core_memory" });
});

/** Reconhecimento por evidência acumulada em canais de características independentes. */
app.post("/api/knowledge/recognize-evidence", (req, res) => {
  const rawFeatures = Array.isArray(req.body?.features) ? req.body.features : [];
  if (rawFeatures.length === 0 || rawFeatures.length > 40) {
    return res.status(400).json({ error: "Informe entre 1 e 40 características." });
  }
  const features = rawFeatures
    .filter((item: unknown): item is Record<string, unknown> =>
      Boolean(item) && typeof item === "object"
    )
    .map((item: Record<string, unknown>) => ({
      relation: String(item.relation ?? "").trim().slice(0, 80),
      target: String(item.target ?? "").trim().slice(0, 64),
      ...(item.channel ? { channel: String(item.channel).trim().slice(0, 40) } : {}),
      ...(Number.isFinite(Number(item.weight)) ? { weight: Number(item.weight) } : {}),
    }))
    .filter((item: { relation: string; target: string }) =>
      item.relation.length > 1 && item.target.length > 1
    )
    .slice(0, 40);
  if (!features.length || features.length !== rawFeatures.length) {
    return res.status(400).json({ error: "Todas as características devem conter relation e target válidos." });
  }
  const topK = Math.round(boundedNumber(req.body?.topK, 5, 1, 20));
  const minScore = boundedNumber(req.body?.minScore, 0, 0, 1);
  const results = brain.recognizeFromEvidence(features, { topK, minScore });
  return res.json({
    results,
    matched: results.length > 0,
    method: "independent_feature_channel_evidence",
    usesExternalModel: false,
  });
});

/** Prévia segura de poda e candidatos de regeneração; não modifica a memória. */
app.post("/api/research/structure/preview", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  const preview = brain.previewStructuralEvolution({
    maxWeight: boundedNumber(req.body?.maxWeight, 0.02, 0, 5),
    maxUses: Math.round(boundedNumber(req.body?.maxUses, 1, 0, 10_000)),
    minCoOccurrences: Math.round(boundedNumber(req.body?.minCoOccurrences, 3, 1, 500)),
    minAgeDays: boundedNumber(req.body?.minAgeDays, 7, 0, 3_650),
    protectImportance: boundedNumber(req.body?.protectImportance, 0.7, 0, 1),
  });
  return res.json({
    source: "stored_experiences_and_synapses",
    ...preview,
  });
});

/** Reconhecimento estrutural por características; não usa o Qwen nem conhecimento externo. */
app.post("/api/knowledge/recognize", (req, res) => {
  const rawFeatures = Array.isArray(req.body?.features) ? req.body.features : [];
  if (rawFeatures.length === 0 || rawFeatures.length > 40) {
    return res.status(400).json({ error: "Informe entre 1 e 40 características." });
  }
  const features = rawFeatures
    .filter((item: unknown): item is Record<string, unknown> =>
      Boolean(item) && typeof item === "object"
    )
    .map((item: Record<string, unknown>) => ({
      relation: String(item.relation ?? "").trim().slice(0, 80),
      target: String(item.target ?? "").trim().slice(0, 64),
    }))
    .filter((item: { relation: string; target: string }) =>
      item.relation.length > 1 && item.target.length > 1
    )
    .slice(0, 40);
  if (features.length === 0) {
    return res.status(400).json({
      error: "Informe características no formato { relation, target }.",
    });
  }
  const results = brain.recognizeFromEvidence(features, { topK: 5 });
  return res.json({
    results,
    matched: results.length > 0,
    method: "independent_feature_channel_evidence",
    usesExternalModel: false,
  });
});

app.get("/api/conversations", (req, res) => {
  const limit = Math.round(boundedNumber(req.query.limit, 30, 1, 100));
  res.json({ conversations: store.listConversations(limit) });
});

app.get("/api/conversations/:id/messages", (req, res) => {
  const conversation = store.getConversation(req.params.id);
  if (!conversation) return res.status(404).json({ error: "Conversa não encontrada." });
  return res.json({ conversation, messages: store.getConversationMessages(conversation.id, 500) });
});

app.post("/api/chat", chatRateLimit, chatConcurrency, async (req, res) => {
  const message = String(req.body?.message || "").trim();
  if (!message) return res.status(400).json({ error: "Mensagem vazia." });
  if (message.length > 4_000) {
    return res.status(413).json({ error: "A mensagem deve ter no máximo 4.000 caracteres." });
  }
  const requestId = String(req.body?.requestId || "").trim().slice(0, 120) || null;
  const requestedConversationId = String(req.body?.conversationId || "").trim().slice(0, 128);
  const explicitLearn = req.body?.learn === true || String(req.body?.learn ?? "").toLowerCase() === "true";
  if (req.body?.conversationId !== undefined && String(req.body.conversationId).length > 128) {
    return res.status(400).json({ error: "Identificador de conversa inválido." });
  }
  const conversation = requestedConversationId
    ? store.getConversation(requestedConversationId)
    : null;
  if (requestedConversationId && !conversation) {
    return res.status(404).json({ error: "Conversa não encontrada." });
  }
  const dedupeKey = requestId
    ? `${requestedConversationId || "new"}:${requestId}`
    : null;
  const work = async () => {
  const activeConversation = conversation ?? store.createConversation(
    message.slice(0, 64) || "Nova conversa"
  );
  const t0 = performance.now();
  const shouldLearnUserFacts = shouldLearnFromMessage(message, explicitLearn);
  try {
    console.log("[MEMORY] Mensagem recebida.");
    const commonalityQuery = /\b(em comum|compartilham|semelhanças?|semelhantes?|parecidos?|parecidas?|similaridade|similares?)\b/i.test(message);
    const relationQuery = commonalityQuery ||
      /\b(diferenças?|diferencia|diferenciam|diferentes?|comparar|compare)\b/i.test(message);
    const concepts = relationQuery
      ? await extractEntities(message).catch((error) => {
          console.warn("[ENTITIES] Extração falhou; usando fallback lexical da mensagem.", error);
          return fallbackConceptsFromText(message);
        })
      : await extractConcepts(message).catch((error) => {
          console.warn("[CONCEPTS] Extração falhou; usando fallback lexical da mensagem.", error);
          return fallbackConceptsFromText(message);
        });
    const queryEntities = relationQuery ? concepts : [];
    const retrievalConcepts = commonalityQuery && queryEntities.length ? queryEntities : concepts;
    const userMessage = store.appendMessage({
      conversationId: activeConversation.id,
      role: "user",
      content: message,
      concepts: retrievalConcepts,
      requestId,
    });

    // Recupera a memória existente antes da resposta. A experiência só é aprendida
    // depois que o Qwen respondeu, usando a conversa completa.
    const { activated, signals, traces: propagationTraces } = brain.activateWithSignals(retrievalConcepts, 2, false);
    const predictions = brain.predictAssociations(retrievalConcepts, 4, false);
    const related = brain.state.experiences
      .filter((experience) => experience.concepts.some((concept) => retrievalConcepts.includes(concept)))
      .slice(0, 4)
      .map((experience) => experience.input);

    const retrievalConfig = {
      maxCurrentMessages: Number(process.env.MEMORY_CURRENT_MESSAGES || 8),
      maxCrossMessages: Number(process.env.MEMORY_CROSS_MESSAGES || 4),
      maxSnippetChars: Number(process.env.MEMORY_SNIPPET_CHARS || 260),
      minRelevanceScore: Number(process.env.MEMORY_MIN_SCORE || 0.16),
      summarizeThreshold: Number(process.env.MEMORY_SUMMARY_THRESHOLD || 12),
    };
    const episodic = retrieveEpisodicContext(store, {
      conversationId: activeConversation.id,
      currentMessageId: userMessage.id,
      query: message,
      queryConcepts: retrievalConcepts,
      neuralAssociatedConcepts: predictions.map((prediction) => prediction.label),
    }, retrievalConfig);
    const promptContext = buildPromptContext({
      episodic,
      activatedNeurons: activated.map((neuron) => ({ label: neuron.label, activation: neuron.activation })),
      predictedAssociations: predictions.map((prediction) => ({ label: prediction.label, activation: prediction.activation })),
    });
    const seedMatches = retrievalConcepts.flatMap((label) => {
      const neuron = findNeuronByLabel(brain.state.neurons, label);
      return neuron ? [{ query: label, neuron: neuron.label, id: neuron.id }] : [];
    });
    const missingSeeds = retrievalConcepts.filter((label) =>
      !findNeuronByLabel(brain.state.neurons, label)
    );
    const knowledgeQuestion = isKnowledgeQuestion(message);
    // Relações factuais são recuperadas ANTES da geração da resposta.
    const sharedRelations = commonalityQuery ? brain.sharedRelations(queryEntities) : [];
    const subjectRelations = relationQuery
      ? brain.relationsForSubjects(queryEntities)
      : knowledgeQuestion
        ? brain.relationsForSubjects(retrievalConcepts)
        : [];
    const groundedFacts = commonalityQuery
      ? sharedRelations
      : subjectRelations;
    const recoveredIds = new Set([
      ...activated.map((neuron) => neuron.id),
      ...predictions.map((prediction) => prediction.neuronId),
    ]);
    console.log(`[EPISODIC] ${episodic.currentMessages.length + episodic.crossConversationEpisodes.length} mensagens relevantes recuperadas.`);
    console.log(`[NEURAL] ${seedMatches.length}/${retrievalConcepts.length} conceitos-guia encontrados: ${seedMatches.map((item) => `${item.query}→${item.neuron}`).join(", ") || "nenhum"}.`);
    if (missingSeeds.length) console.log(`[NEURAL] Conceitos-guia sem neurônio correspondente: ${missingSeeds.join(", ")}.`);
    console.log(`[NEURAL] ${activated.length} neurônios ativados (inclui sementes): ${activated.slice(0, 15).map((neuron) => `${neuron.label}=${neuron.activation.toFixed(2)}`).join(", ") || "nenhum"}.`);
    console.log(`[NEURAL] ${predictions.length} previsões associativas; ${recoveredIds.size} neurônios distintos recuperados.`);
    const tracedTargets = propagationTraces.filter((trace) => !trace.isSeed);
    console.log(`[NEURAL-TRACE] ${tracedTargets.length} conceitos com trilhas; ${tracedTargets.reduce((sum, trace) => sum + trace.paths.length, 0)} caminhos explicativos registrados.`);
    for (const trace of tracedTargets.slice(0, 8)) {
      const bestPath = trace.paths[0];
      if (bestPath) console.log(`[NEURAL-TRACE] ${trace.label}: ${bestPath.labels.join(" → ")} (produto dos pesos=${bestPath.pathWeightProduct.toFixed(4)}).`);
    }
    console.log("[CONTEXT] Contexto consolidado.");
    // O Qwen é a camada conversacional; a rede neural é a camada de memória e
    // associação. Mesmo perguntas factuais passam pelo modelo, com as memórias
    // recuperadas fornecidas como contexto, nunca como substituto da conversa.
    const groundedRelationsForPrompt = groundedFacts.map((fact) => ({
      subjects: "subjects" in fact
        ? fact.subjects
        : [fact.subject ?? retrievalConcepts[0] ?? "Conceito"],
      relation: fact.relation,
      object: fact.object,
      evidenceCount: fact.evidenceCount,
      confidence: fact.confidence,
    }));
    console.log("[OLLAMA] Enviando mensagem e contexto neural ao Qwen.");
    const reply = await generateReply(
      message,
      related,
      activated.map((neuron) => `${neuron.label} (${neuron.activation.toFixed(2)})`),
      predictions.map((prediction) => `${prediction.label} (${prediction.activation.toFixed(2)})`),
      undefined,
      promptContext,
      groundedRelationsForPrompt
    );
    if (!reply.trim()) throw new Error("A camada de resposta retornou um texto vazio.");

    // A resposta do Qwen pode contribuir para associações, mas nunca é evidência factual.
    // Extraímos conceitos separadamente da resposta e mantemos relações factuais
    // restritas ao texto literal enviado pelo usuário.
    const assistantConcepts = await extractConcepts(reply.trim()).catch((error) => {
      console.warn("[CONCEPTS] Extração da resposta do Qwen falhou; mantendo conceitos do usuário.", error);
      return fallbackConceptsFromText(reply.trim());
    });
    const conversationRelations = shouldLearnUserFacts
      ? await extractRelations(message).catch((error) => {
          console.warn("[RELATIONS] Extração da mensagem do usuário falhou; nenhuma relação factual será aprendida.", error);
          return [];
        })
      : [];
    const learnableConcepts = [...new Set([
      ...concepts,
      ...assistantConcepts,
      ...conversationRelations.flatMap((relation) => [relation.source, relation.target]),
    ])].slice(0, 20);
    const experienceInput = `USUÁRIO: ${message}\nQWEN: ${reply.trim()}`;
    // O aprendizado associativo ocorre mesmo em perguntas factuais. O LearningEngine
    // só aceita relações factuais com evidenceSource=user e trecho literal do usuário.
    const learned = learnableConcepts.length > 0
      ? brain.learn(
          experienceInput,
          learnableConcepts,
          conversationRelations.map((relation) => ({ ...relation, evidenceSource: "user" as const }))
        )
      : null;
    const assistantMessage = store.appendMessage({
      conversationId: activeConversation.id,
      role: "assistant",
      content: reply.trim(),
      concepts: learned ? learnableConcepts : [],
      requestId,
    });
    if (learned) persist();
    lastProcessingMs = Number((performance.now() - t0).toFixed(2));
    maybeUpdateConversationSummary(store, activeConversation, retrievalConfig);

    console.log(`[LEARNING] Conversa assimilada: ${learnableConcepts.length} conceitos, ${learned?.associativeGrowth.createdNeurons ?? 0} neurônios novos, ${conversationRelations.length} relações explícitas, ${learned?.associativeGrowth.createdSynapses ?? 0} sinapses candidatas criadas, ${learned?.associativeGrowth.reinforcedSynapses ?? 0} reforçadas.`);
    console.log("[CHAT] Resposta gerada e conversa registrada.");

    return {
      reply,
      conversationId: activeConversation.id,
      conversationTitle: activeConversation.title,
      context: {
        continuityDetected: episodic.continuityDetected,
        episodicMessageIds: [...episodic.currentMessages.map((item) => item.id), ...episodic.crossConversationEpisodes.map((item) => item.id)],
        episodicCount: episodic.currentMessages.length + episodic.crossConversationEpisodes.length,
        neuralCount: recoveredIds.size,
      },
      concepts: learned ? learnableConcepts : retrievalConcepts,
      queryEntities,
      sharedRelations,
      subjectRelations,
      learnedRelations: learned ? conversationRelations : [],
      relationReport: learned?.relationReport ?? null,
      knowledgeAcquisition: {
        attempted: Boolean(learned),
        source: learned ? "conversation" : "none",
        learnedRelations: learned ? conversationRelations.length : 0,
        assistantOutputUsedAsEvidence: false,
        assistantOutputUsedForAssociativeLearning: Boolean(learned && assistantConcepts.length > 0),
        assistantConceptsLearned: learned ? assistantConcepts.filter((concept) => learnableConcepts.includes(concept)).length : 0,
      },
      associativeLearning: learned?.associativeGrowth ?? {
        createdNeurons: 0,
        createdSynapses: 0,
        reinforcedSynapses: 0,
        newlyConsolidatedAssociations: 0,
      },
      activated: activated.map((neuron) => ({
        id: neuron.id,
        label: neuron.label,
        activation: neuron.activation,
        z: neuron.z,
      })),
      signals,
      predictions,
      neuralDiagnostics: {
        seedMatches,
        missingSeeds,
        activatedCount: activated.length,
        predictionCount: predictions.length,
        uniqueRecoveredCount: recoveredIds.size,
        tracedTargetCount: tracedTargets.length,
        pathCount: tracedTargets.reduce((sum, trace) => sum + trace.paths.length, 0),
      },
      propagationTraces,
      evaluation: learned?.evaluation ?? null,
      loss: learned?.loss ?? null,
      assistantMessageId: assistantMessage.id,
      stats: getExtendedStats(),
    };
  } catch (error) {
    console.error("[CHAT] Falha ao concluir a resposta; mensagem do usuário permanece registrada.", error);
    throw error;
  }
  };

  const responsePromise = dedupeKey
    ? runDeduplicated(inFlightChats, dedupeKey, work)
    : work();
  try {
    return res.json(await responsePromise);
  } catch (error) {
    console.error("[CHAT] Não foi possível concluir a requisição.", error);
    return res.status(502).json({
      error: "Não foi possível concluir a conversa. Verifique o servidor e o Ollama.",
    });
  }
});

/**
 * Aprendizado direto na rede neural sem depender da LLM.
 */
app.post("/api/learn", operatorGuard, (req, res) => {
  const input = String(req.body?.input || "").trim();
  if (input.length > 4_000) {
    return res.status(413).json({ error: "O texto de aprendizagem deve ter no máximo 4.000 caracteres." });
  }
  if (Array.isArray(req.body?.concepts) && req.body.concepts.length > 20) {
    return res.status(400).json({ error: "Informe no máximo 20 conceitos por experiência." });
  }
  if (Array.isArray(req.body?.relations) && req.body.relations.length > 12) {
    return res.status(400).json({ error: "Informe no máximo 12 relações por experiência." });
  }
  const concepts = Array.isArray(req.body?.concepts)
    ? req.body.concepts.map((value: unknown) => String(value).trim().slice(0, 64)).filter((value: string) => value.length > 1)
    : [];
  // Relações vindas da API são tratadas como pistas não verificadas: não entram
  // no canal factual "user". Os extremos ainda são adicionados como conceitos
  // para formar associações candidatas, nunca como conhecimento comprovado.
  const relations = Array.isArray(req.body?.relations)
    ? req.body.relations
        .filter((item: unknown): item is Record<string, unknown> =>
          Boolean(item) && typeof item === "object"
        )
        .map((item: Record<string, unknown>) => ({
          source: String(item.source ?? "").trim().slice(0, 64),
          relation: String(item.relation ?? "").trim().slice(0, 80),
          target: String(item.target ?? "").trim().slice(0, 64),
        }))
        .filter((item: { source: string; relation: string; target: string }) =>
          item.source.length > 1 && item.relation.length > 1 && item.target.length > 1
        )
        .slice(0, 12)
    : [];
  const learnConcepts = [...new Set([
    ...concepts,
    ...relations.flatMap((item: { source: string; target: string }) => [item.source, item.target]),
  ])].slice(0, 20);
  if (!learnConcepts.length) {
    return res.status(400).json({ error: "Informe ao menos um conceito ou relação válida." });
  }
  const t0 = performance.now();
  const learned = brain.learn(input || learnConcepts.join(", "), learnConcepts, []);
  const { activated, signals, traces } = brain.activateWithSignals(concepts, 2);
  persist();
  lastProcessingMs = Number((performance.now() - t0).toFixed(2));
  return res.json({
    learned,
    activated,
    signals,
    traces,
    stats: getExtendedStats(),
  });
});

app.post("/api/activate", (req, res) => {
  const labels = Array.isArray(req.body?.concepts)
    ? req.body.concepts.map(String)
    : [];
  if (labels.length > 20 || labels.some((label: string) => label.length > 64)) {
    return res.status(400).json({ error: "Informe até 20 conceitos com no máximo 64 caracteres cada." });
  }
  const depth = boundedNumber(req.body?.depth, 2, 0, 4);
  const { activated, signals, traces } = brain.activateWithSignals(labels, depth);
  const predictions = brain.predictAssociations(labels, 5);
  // Recuperação é uma operação de leitura; não persistir ativações transitórias.
  res.json({ activated, signals, traces, predictions, stats: brain.stats() });
});

app.post("/api/config", operatorGuard, (req, res) => {
  const body = req.body ?? {};
  const learningRate = optionalBoundedNumber(body.learningRate, 0.0001, 2);
  const hebbianRate = optionalBoundedNumber(body.hebbianRate, 0, 0.5);
  const decayRate = optionalBoundedNumber(body.decayRate, 0, 0.1);
  const maxNeurons = optionalBoundedNumber(body.maxNeurons, 10, 500);
  const maxSynapses = optionalBoundedNumber(body.maxSynapses, 10, 4_000);
  const gradientClip = optionalBoundedNumber(body.gradientClip, 0.01, 10);
  if ([learningRate, hebbianRate, decayRate, maxNeurons, maxSynapses, gradientClip].some((value) => value === null)) {
    return res.status(400).json({ error: "Os parâmetros numéricos devem ser finitos e válidos." });
  }
  if (body.defaultActivation !== undefined && !ACTIVATION_TYPES.includes(body.defaultActivation)) {
    return res.status(400).json({ error: "Função de ativação inválida." });
  }
  if (body.lossFn !== undefined && !["mse", "mae", "bce"].includes(body.lossFn)) {
    return res.status(400).json({ error: "Função de perda inválida." });
  }
  const updated = brain.updateConfig({
    ...(learningRate !== undefined ? { learningRate: learningRate as number } : {}),
    ...(hebbianRate !== undefined ? { hebbianRate: hebbianRate as number } : {}),
    ...(decayRate !== undefined ? { decayRate: decayRate as number } : {}),
    ...(maxNeurons !== undefined ? { maxNeurons: Math.round(maxNeurons as number) } : {}),
    ...(maxSynapses !== undefined ? { maxSynapses: Math.round(maxSynapses as number) } : {}),
    ...(gradientClip !== undefined ? { gradientClip: gradientClip as number } : {}),
    ...(body.defaultActivation !== undefined ? { defaultActivation: body.defaultActivation as ActivationType } : {}),
    ...(body.lossFn !== undefined ? { lossFn: body.lossFn as LossType } : {}),
  });
  persist();
  res.json({ config: updated, stats: brain.stats() });
});

app.patch("/api/neurons/:id", operatorGuard, (req, res) => {
  const neuron = brain.getNeuronById(String(req.params.id));
  if (!neuron) {
    return res.status(404).json({ error: "Neurônio não encontrado." });
  }
  if (req.body?.bias !== undefined) {
    const bias = Number(req.body.bias);
    if (!Number.isFinite(bias)) {
      return res.status(400).json({ error: "Bias deve ser um número finito." });
    }
    neuron.bias = boundedNumber(bias, neuron.bias, -10, 10);
  }
  if (req.body?.activationFn !== undefined) {
    if (!ACTIVATION_TYPES.includes(req.body.activationFn)) {
      return res.status(400).json({ error: "Função de ativação inválida." });
    }
    neuron.activationFn = req.body.activationFn as ActivationType;
  }
  persist();
  return res.json({ neuron, stats: getExtendedStats() });
});

app.post("/api/synapses", operatorGuard, (req, res) => {
  const sourceId = String(req.body?.sourceId || "").trim().slice(0, 128);
  const targetId = String(req.body?.targetId || "").trim().slice(0, 128);
  if (!sourceId || !targetId) {
    return res.status(400).json({ error: "sourceId e targetId são obrigatórios." });
  }
  const requestedWeight = req.body?.weight === undefined ? 0.25 : Number(req.body.weight);
  if (!Number.isFinite(requestedWeight)) {
    return res.status(400).json({ error: "O peso deve ser um número finito." });
  }
  const weight = boundedNumber(requestedWeight, 0.25, -5, 5);
  try {
    const existing = brain.state.synapses.find((synapse) =>
      synapse.source_id === sourceId && synapse.target_id === targetId
    );
    const previousWeight = existing?.weight;
    const result = brain.connectNeurons(sourceId, targetId, weight);
    if (result.created) {
      recordSynapseChange(result.synapse, result.synapse.weight, result.synapse.weight, "created:manual", 30, {
        originType: "manual",
        actor: "operator",
      });
    } else if (previousWeight !== undefined && previousWeight !== result.synapse.weight) {
      recordSynapseChange(result.synapse, previousWeight, result.synapse.weight, "manual_edit", 30, {
        originType: "manual",
        actor: "operator",
      });
    }
    persist();
    return res.json({ ...result, stats: getExtendedStats() });
  } catch (error) {
    return res.status(400).json({
      error:
        error instanceof Error ? error.message : "Erro ao criar sinapse.",
    });
  }
});

app.patch("/api/synapses/:id", operatorGuard, (req, res) => {
  const synapse = brain.state.synapses.find((item) => item.id === String(req.params.id));
  if (!synapse) {
    return res.status(404).json({ error: "Sinapse não encontrada." });
  }
  if (req.body?.weight === undefined) {
    return res.status(400).json({ error: "Informe o novo peso da sinapse." });
  }
  const requestedWeight = Number(req.body.weight);
  if (!Number.isFinite(requestedWeight)) {
    return res.status(400).json({ error: "O peso deve ser um número finito." });
  }

  const nextWeight = boundedNumber(requestedWeight, synapse.weight, -5, 5);
  const previousWeight = synapse.weight;
  if (nextWeight !== previousWeight) {
    recordSynapseChange(synapse, previousWeight, nextWeight, "manual_edit", 30, {
      originType: "manual",
      actor: "operator",
    });
    persist();
  }
  return res.json({ synapse, stats: getExtendedStats() });
});

app.post("/api/synapses/:id/undo", operatorGuard, (req, res) => {
  const synapse = brain.state.synapses.find((item) => item.id === String(req.params.id));
  if (!synapse) {
    return res.status(404).json({ error: "Sinapse não encontrada." });
  }
  const latestChange = synapse.changeHistory[0];
  if (!latestChange || latestChange.reason.startsWith("created:")) {
    // Se a criação for o único evento ainda não desfeito, desfazer remove a conexão.
    const index = brain.state.synapses.findIndex((item) => item.id === synapse.id);
    if (index < 0) {
      return res.status(404).json({ error: "Sinapse não encontrada." });
    }
    const [deletedSynapse] = brain.state.synapses.splice(index, 1);
    persist();
    return res.json({ removedConnection: true, deletedSynapse, stats: getExtendedStats() });
  }
  if (latestChange.reason.startsWith("undo:")) {
    return res.status(409).json({ error: "A última alteração desta sinapse já foi desfeita." });
  }

  const currentWeight = synapse.weight;
  recordSynapseChange(
    synapse,
    currentWeight,
    latestChange.weightBefore,
    `undo:${latestChange.reason}`,
    30,
    {
      originType: latestChange.originType ?? "unknown",
      actor: "operator",
    }
  );
  persist();
  return res.json({ synapse, undone: latestChange, stats: getExtendedStats() });
});

app.delete("/api/synapses/:id", operatorGuard, (req, res) => {
  const index = brain.state.synapses.findIndex((item) => item.id === String(req.params.id));
  if (index < 0) {
    return res.status(404).json({ error: "Sinapse não encontrada." });
  }
  const [deletedSynapse] = brain.state.synapses.splice(index, 1);
  persist();
  return res.json({ deletedSynapse, stats: getExtendedStats() });
});

app.post("/api/decay", operatorGuard, (_req, res) => {
  const result = brain.applyDecay();
  persist();
  res.json({ ...result, stats: brain.stats() });
});

/**
 * Laboratório de Experimentos: executa um passo matemático real (forward + perda + backprop).
 */
/**
 * Treinamento supervisionado isolado. Os dados de validação são variantes não
 * utilizadas no ajuste dos pesos; a rede principal associativa não é modificada.
 */
app.get("/api/supervised/status", (_req, res) => {
  return res.json({
    candidateAvailable: Boolean(supervisedCandidate),
    candidateApproved: Boolean(supervisedCandidate?.report.approved),
    active: Boolean(activeSupervisedNetwork),
    rollbackAvailable: Boolean(previousSupervisedNetwork),
  });
});

app.post("/api/supervised/train", operatorGuard, expensiveRateLimit, expensiveConcurrency, (req, res) => {
  try {
    const requestedLearningRate = Number(req.body?.learningRate ?? 0.8);
    const requestedEpochs = Number(req.body?.epochs ?? 3000);
    if (!Number.isFinite(requestedLearningRate) || !Number.isFinite(requestedEpochs)) {
      return res.status(400).json({ error: "Taxa de aprendizado e épocas devem ser números finitos." });
    }
    const learningRate = boundedNumber(requestedLearningRate, 0.8, 0.01, 2);
    const epochs = Math.round(boundedNumber(requestedEpochs, 3000, 100, 5_000));
    const trainingData = [
      { inputs: [0, 0], targets: [0] },
      { inputs: [0, 1], targets: [1] },
      { inputs: [1, 0], targets: [1] },
      { inputs: [1, 1], targets: [0] },
    ];
    // Holdout com entradas próximas aos cantos, mas não idênticas às amostras de treino.
    const validationData = [
      { inputs: [0.05, 0.05], targets: [0] },
      { inputs: [0.05, 0.95], targets: [1] },
      { inputs: [0.95, 0.05], targets: [1] },
      { inputs: [0.95, 0.95], targets: [0] },
    ];
    const network = new MultilayerNetwork([2, 4, 1], ["linear", "tanh", "sigmoid"]);
    const training = network.train(trainingData, {
      learningRate,
      epochs,
      batchSize: 1,
      lossFn: "mse",
      stopLossThreshold: 0.002,
      gradientClip: 5,
      shuffle: true,
      recordHistory: false,
    });
    const validation = network.evaluate(validationData, "mse", 0.5);
    const criteria = { minAccuracy: 1, maxValidationLoss: 0.08 };
    const approved =
      training.converged &&
      validation.accuracy >= criteria.minAccuracy &&
      validation.averageLoss <= criteria.maxValidationLoss;
    const report: SupervisedTrainingReport = {
      training: {
        epochsRun: training.epochsRun,
        converged: training.converged,
        finalLoss: Number(training.finalLoss.toFixed(6)),
      },
      validation: {
        averageLoss: Number(validation.averageLoss.toFixed(6)),
        accuracy: Number(validation.accuracy.toFixed(4)),
        predictions: validation.predictions,
      },
      approved,
      autoApplied: false,
      candidateAvailable: true,
      active: false,
      criteria,
    };
    supervisedCandidate = { network, report };
    if (approved && req.body?.autoApply === true) {
      previousSupervisedNetwork = activeSupervisedNetwork;
      activeSupervisedNetwork = network;
      report.autoApplied = true;
      report.active = true;
    }
    persistSupervisedState();
    return res.json(report);
  } catch (error) {
    supervisedCandidate = null;
    persistSupervisedState();
    return res.status(400).json({
      error: error instanceof Error ? error.message : "Falha no treinamento supervisionado.",
    });
  }
});

app.post("/api/supervised/apply", operatorGuard, (_req, res) => {
  if (!supervisedCandidate) {
    return res.status(409).json({ error: "Nenhum treinamento candidato disponível." });
  }
  if (!supervisedCandidate.report.approved) {
    return res.status(409).json({ error: "Treinamento reprovado na validação; aprendizado não aplicado." });
  }
  previousSupervisedNetwork = activeSupervisedNetwork;
  activeSupervisedNetwork = supervisedCandidate.network;
  persistSupervisedState();
  return res.json({ applied: true, active: true, rollbackAvailable: Boolean(previousSupervisedNetwork) });
});

app.post("/api/supervised/rollback", operatorGuard, (_req, res) => {
  if (!previousSupervisedNetwork) {
    return res.status(409).json({ error: "Não existe uma versão anterior para restaurar." });
  }
  activeSupervisedNetwork = previousSupervisedNetwork;
  previousSupervisedNetwork = null;
  persistSupervisedState();
  return res.json({ rolledBack: true, active: true, rollbackAvailable: false });
});

app.post("/api/supervised/predict", (req, res) => {
  if (!activeSupervisedNetwork) {
    return res.status(409).json({ error: "Ainda não existe um modelo supervisionado aplicado." });
  }
  if (!Array.isArray(req.body?.inputs) || req.body.inputs.length > 64) {
    return res.status(400).json({ error: "Informe um vetor de entrada numérico válido." });
  }
  const inputs = req.body.inputs.map(Number);
  if (inputs.length !== activeSupervisedNetwork.inputIds.length ||
      inputs.some((value: number) => !Number.isFinite(value) || Math.abs(value) > 10)) {
    return res.status(400).json({ error: "Informe valores finitos entre -10 e 10 com o tamanho esperado pelo modelo." });
  }
  return res.json({
    prediction: activeSupervisedNetwork.forward(inputs),
    model: "active_supervised_mlp",
    associativeMemoryChanged: false,
  });
});

app.post("/api/experiment/step", (req, res) => {
  try {
    const inputs = Array.isArray(req.body?.inputs) ? req.body.inputs.map(Number) : [2, 3];
    const weights = Array.isArray(req.body?.weights) ? req.body.weights.map(Number) : [0.5, -1];
    const bias = Number(req.body?.bias ?? 0.5);
    const target = req.body?.target !== undefined && req.body?.target !== ""
      ? Number(req.body.target)
      : undefined;
    const requestedLearningRate = Number(req.body?.learningRate ?? 0.1);
    const activationFn = (req.body?.activationFn ?? "sigmoid") as ActivationType;
    const lossFn = (req.body?.lossFn ?? "mse") as LossType;

    if (inputs.length === 0 || inputs.length > 64 || weights.length !== inputs.length ||
        [...inputs, ...weights, bias, requestedLearningRate, ...(target === undefined ? [] : [target])]
          .some((value) => !Number.isFinite(value) || Math.abs(value) > 10_000)) {
      return res.status(400).json({ error: "Entradas, pesos, bias e alvo devem ser vetores finitos e limitados, de tamanhos compatíveis." });
    }
    if (!ACTIVATION_TYPES.includes(activationFn) || !["mse", "mae", "bce"].includes(lossFn)) {
      return res.status(400).json({ error: "Função de ativação ou perda inválida." });
    }
    if (target !== undefined && (lossFn === "bce" ? target < 0 || target > 1 : Math.abs(target) > 10_000)) {
      return res.status(400).json({ error: "Alvo fora do intervalo permitido para a função de perda." });
    }
    const learningRate = boundedNumber(requestedLearningRate, 0.1, 0.0001, 2);

    const result = runExperimentStep({
      inputs,
      weights,
      bias,
      activationFn,
      target,
      learningRate,
      lossFn,
    });
    return res.json(result);
  } catch (error) {
    return res.status(400).json({
      error: error instanceof Error ? error.message : "Erro no experimento.",
    });
  }
});

/**
 * Experimento XOR real com MLP (2 -> 4 -> 1) e Backpropagation + SGD.
 */
app.post("/api/experiment/xor", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  try {
    const requestedLearningRate = Number(req.body?.learningRate ?? 0.8);
    const requestedEpochs = Number(req.body?.epochs ?? 1500);
    const requestedHiddenSize = Number(req.body?.hiddenSize ?? 4);
    if (![requestedLearningRate, requestedEpochs, requestedHiddenSize].every(Number.isFinite)) {
      return res.status(400).json({ error: "Parâmetros do experimento devem ser números finitos." });
    }
    const learningRate = boundedNumber(requestedLearningRate, 0.8, 0.01, 2);
    const epochs = Math.round(boundedNumber(requestedEpochs, 1500, 10, 3_000));
    const hiddenSize = Math.round(boundedNumber(requestedHiddenSize, 4, 2, 12));

    const mlp = buildFeedforwardNetwork(
      [2, hiddenSize, 1],
      ["linear", "sigmoid", "sigmoid"]
    );
    const dataset = [
      { inputs: [0, 0], targets: [0] },
      { inputs: [0, 1], targets: [1] },
      { inputs: [1, 0], targets: [1] },
      { inputs: [1, 1], targets: [0] },
    ];

    const training = trainNetwork(
      mlp.neurons,
      mlp.synapses,
      mlp.inputIds,
      mlp.outputIds,
      dataset,
      {
        learningRate,
        epochs,
        batchSize: 1,
        lossFn: "mse",
        stopLossThreshold: 0.002,
        gradientClip: 5.0,
      }
    );

    const predictions = dataset.map((sample) => {
      const inputMap = new Map<string, number>();
      mlp.inputIds.forEach((id, idx) => inputMap.set(id, sample.inputs[idx]));
      const { outputs } = forwardDAG(mlp.neurons, mlp.synapses, inputMap);
      const yHat = outputs.get(mlp.outputIds[0])?.activation ?? 0;
      return {
        inputs: sample.inputs,
        target: sample.targets[0],
        prediction: Number(yHat.toFixed(4)),
      };
    });

    return res.json({
      epochsRun: training.epochsRun,
      converged: training.converged,
      finalLoss: Number(training.finalLoss.toFixed(6)),
      history: training.history.filter(
        (_, i, arr) => i % Math.max(1, Math.floor(arr.length / 40)) === 0 || i === arr.length - 1
      ),
      predictions,
    });
  } catch (error) {
    return res.status(400).json({
      error: error instanceof Error ? error.message : "Erro no experimento XOR.",
    });
  }
});

/**
 * Experimento Perceptron Clássico (AND / OR).
 */
app.post("/api/experiment/perceptron", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  try {
    const gate = String(req.body?.gate || "AND").toUpperCase();
    const requestedLearningRate = Number(req.body?.learningRate ?? 0.2);
    const requestedEpochs = Number(req.body?.maxEpochs ?? 50);
    if (gate !== "AND" && gate !== "OR") {
      return res.status(400).json({ error: "A porta deve ser AND ou OR." });
    }
    if (!Number.isFinite(requestedLearningRate) || !Number.isFinite(requestedEpochs)) {
      return res.status(400).json({ error: "Taxa e épocas devem ser números finitos." });
    }
    const learningRate = boundedNumber(requestedLearningRate, 0.2, 0.001, 2);
    const maxEpochs = Math.round(boundedNumber(requestedEpochs, 50, 1, 500));
    if (req.body?.activationFn !== undefined &&
        req.body.activationFn !== "step" && req.body.activationFn !== "bipolar_step") {
      return res.status(400).json({ error: "Ativação do perceptron inválida." });
    }
    const activationFn = (req.body?.activationFn === "bipolar_step"
      ? "bipolar_step"
      : "step") as PerceptronActivation;

    const negTarget = activationFn === "bipolar_step" ? -1 : 0;
    const dataset =
      gate === "OR"
        ? [
            { inputs: [0, 0], target: negTarget },
            { inputs: [0, 1], target: 1 },
            { inputs: [1, 0], target: 1 },
            { inputs: [1, 1], target: 1 },
          ]
        : [
            { inputs: [0, 0], target: negTarget },
            { inputs: [0, 1], target: negTarget },
            { inputs: [1, 0], target: negTarget },
            { inputs: [1, 1], target: 1 },
          ];

    const p = new Perceptron(2, { activationFn, learningRate });
    const result = p.train(dataset, { learningRate, maxEpochs });
    const predictions = dataset.map((s) => ({
      inputs: s.inputs,
      target: s.target,
      ...p.predictWithDetails(s.inputs),
    }));

    return res.json({ gate, ...result, predictions });
  } catch (error) {
    return res.status(400).json({
      error: error instanceof Error ? error.message : "Erro no Perceptron.",
    });
  }
});

/**
 * Experimento Perceptron Sigmoid + Binary Cross-Entropy + Gradient Descent (AND).
 */
app.post("/api/experiment/sigmoid-and", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  try {
    const requestedLearningRate = Number(req.body?.learningRate ?? 1.0);
    const requestedEpochs = Number(req.body?.epochs ?? 800);
    if (!Number.isFinite(requestedLearningRate) || !Number.isFinite(requestedEpochs)) {
      return res.status(400).json({ error: "Taxa e épocas devem ser números finitos." });
    }
    const learningRate = boundedNumber(requestedLearningRate, 1, 0.001, 2);
    const epochs = Math.round(boundedNumber(requestedEpochs, 800, 10, 2_000));
    const dataset = [
      { inputs: [0, 0], target: 0 },
      { inputs: [0, 1], target: 0 },
      { inputs: [1, 0], target: 0 },
      { inputs: [1, 1], target: 1 },
    ];

    const sp = new SigmoidPerceptron(2, {
      weights: [0.1, -0.1],
      bias: 0.0,
      learningRate,
    });
    const result = sp.train(dataset, {
      learningRate,
      epochs,
      batchSize: 4,
      stopLossThreshold: 0.02,
    });
    const predictions = dataset.map((s) => ({
      inputs: s.inputs,
      target: s.target,
      ...sp.predictWithDetails(s.inputs),
    }));

    return res.json({
      initialWeights: result.initialWeights,
      initialBias: result.initialBias,
      finalWeights: result.finalWeights,
      finalBias: result.finalBias,
      initialLoss: Number(result.initialLoss.toFixed(6)),
      finalLoss: Number(result.finalLoss.toFixed(6)),
      epochsRun: result.epochsRun,
      converged: result.converged,
      history: result.history.filter(
        (_, i, arr) =>
          i % Math.max(1, Math.floor(arr.length / 40)) === 0 ||
          i === arr.length - 1
      ),
      predictions,
    });
  } catch (error) {
    return res.status(400).json({
      error:
        error instanceof Error ? error.message : "Erro no experimento Sigmoid+BCE.",
    });
  }
});


/**
 * Research Council: diagnóstico estrutural da rede, sem chamadas à LLM.
 */
app.get("/api/research/audit", (_req, res) => {
  return res.json(auditNetwork(brain.state.neurons, brain.state.synapses));
});

/**
 * Avaliação externa: os casos são fornecidos pelo operador e não são derivados
 * das experiências usadas no treinamento. A função avalia sobre cópias da rede.
 */
app.post("/api/research/evaluate", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  if (!Array.isArray(req.body?.cases) || req.body.cases.length === 0 || req.body.cases.length > 100) {
    return res.status(400).json({ error: "Informe entre 1 e 100 casos independentes." });
  }
  const cases = req.body.cases
    .filter((item: unknown): item is Record<string, unknown> =>
      Boolean(item) && typeof item === "object"
    )
    .map((item: Record<string, unknown>) => ({
      cueConcepts: Array.isArray(item.cueConcepts)
        ? item.cueConcepts.slice(0, 20).map((value: unknown) => String(value).trim().slice(0, 64)).filter((value: string) => value.length > 1)
        : [],
      expectedConcept: String(item.expectedConcept ?? "").trim().slice(0, 64),
    }))
    .filter((item: { cueConcepts: string[]; expectedConcept: string }) =>
      item.cueConcepts.length > 0 && item.expectedConcept.length > 1
    );
  if (cases.length !== req.body.cases.length) {
    return res.status(400).json({ error: "Cada caso precisa de pistas e um conceito esperado válidos." });
  }

  const results = cases.map((item: { cueConcepts: string[]; expectedConcept: string }) =>
    evaluateMaskedRecovery(
      brain.state.neurons,
      brain.state.synapses,
      item.cueConcepts,
      item.expectedConcept,
      "held_out"
    )
  );
  return res.json({
    evaluationSource: "operator_supplied_holdout",
    independentValidation: true,
    caseCount: results.length,
    metrics: computeAssociativeMetrics(results),
    results,
    memoryMutated: false,
  });
});

/**
 * Prévia de evolução estrutural. A simulação usa cópias e nunca modifica o estado vivo.
 * Para uma avaliação rigorosa, envie casos de teste que não foram usados no treino.
 */
app.post("/api/research/evolution/preview", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  if (Array.isArray(req.body?.cases) && req.body.cases.length > 100) {
    return res.status(400).json({ error: "A prévia aceita no máximo 100 casos." });
  }
  if (req.body?.cases !== undefined && !Array.isArray(req.body.cases)) {
    return res.status(400).json({ error: "cases deve ser um array." });
  }
  const suppliedCases = Array.isArray(req.body?.cases)
    ? req.body.cases
        .filter((item: unknown) => item && typeof item === "object")
        .map((item: any) => ({
          cueConcepts: Array.isArray(item.cueConcepts)
            ? item.cueConcepts.slice(0, 20).map((value: unknown) => String(value).trim().slice(0, 64)).filter((value: string) => value.length > 1)
            : [],
          expectedConcept: String(item.expectedConcept || "").trim().slice(0, 64),
        }))
        .filter((item: MaskedRecoveryCase) => item.cueConcepts.length > 0 && item.expectedConcept)
    : [];
  if (Array.isArray(req.body?.cases) && suppliedCases.length !== req.body.cases.length) {
    return res.status(400).json({ error: "Todos os casos precisam conter pistas e conceito esperado válidos." });
  }
  const cases = suppliedCases.length
    ? suppliedCases
    : deriveRecoveryCases(brain.state.experiences, 100);
  const source = suppliedCases.length ? "provided_test_cases" : "derived_from_training_experiences";
  const audit = auditNetwork(brain.state.neurons, brain.state.synapses);
  const preview = previewSafePruning(
    brain.state.neurons,
    brain.state.synapses,
    cases,
    {
      maxWeight: boundedNumber(req.body?.maxWeight, 0.01, 0, 5),
      maxUses: Math.round(boundedNumber(req.body?.maxUses, 0, 0, 10_000)),
      protectImportance: boundedNumber(req.body?.protectImportance, 0.7, 0, 1),
    }
  );
  return res.json({
    source,
    independentValidation: source === "provided_test_cases",
    caseCount: cases.length,
    audit,
    preview,
  });
});


/**
 * Descoberta de hipóteses a partir das experiências, sem LLM e sem alterar a memória.
 * Use { "demo": true } para executar um conjunto sintético reproduzível.
 */
app.post("/api/research/discovery/run", expensiveRateLimit, expensiveConcurrency, (req, res) => {
  const demo = req.body?.demo === true;
  const experiences = demo
    ? createDiscoveryDemoDataset()
    : brain.state.experiences;
  const report = discoverConceptRules(experiences, {
    holdoutRatio: boundedNumber(req.body?.holdoutRatio, demo ? 0.4 : 0.3, 0.1, 0.5),
    minAntecedentCount: Math.round(boundedNumber(req.body?.minAntecedentCount, 3, 1, 500)),
    minJointCount: Math.round(boundedNumber(req.body?.minJointCount, 2, 1, 500)),
    minTestAntecedentCount: Math.round(boundedNumber(req.body?.minTestAntecedentCount, 2, 1, 500)),
    minLift: boundedNumber(req.body?.minLift, 1.15, 1, 10),
    maxCandidates: Math.round(boundedNumber(req.body?.maxCandidates, 40, 1, 100)),
  });
  return res.json({
    source: demo ? "synthetic_demo_dataset" : "stored_experiences",
    neuralCoreOnly: true,
    memoryMutated: false,
    ...report,
  });
});

// O servidor compilado está em dist/server e a interface em dist/client.
const clientDistPath = fileURLToPath(new URL("../client", import.meta.url));
if (existsSync(clientDistPath)) {
  app.use(express.static(clientDistPath));
  app.get("*", (req, res, next) => {
    if (req.path.startsWith("/api/")) return next();
    return res.sendFile("index.html", { root: clientDistPath });
  });
}

if (!process.env.NEURAL_BRAIN_NO_LISTEN) {
  const port = boundedNumber(process.env.PORT, 3001, 1, 65_535);
  const host = (process.env.HOST || "127.0.0.1").trim();
  const isLoopbackHost = host === "localhost" || host === "::1" ||
    host === "[::1]" || /^127(?:\.\d{1,3}){3}$/.test(host);
  if (!isLoopbackHost) {
    throw new Error(
      "A API do Neural Brain aceita apenas loopback nesta versão. Remova HOST ou use 127.0.0.1; acesso remoto exige uma camada de autenticação dedicada."
    );
  }
  app.listen(port, host, () =>
    console.log(`Neural Brain API v0.3.0 em http://${host}:${port}`)
  );
}

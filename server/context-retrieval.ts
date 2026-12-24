import type { BrainStore, ChatMessageRecord, ConversationRecord } from "./store.js";

export interface RetrievalConfig {
  maxCurrentMessages: number;
  maxCrossMessages: number;
  maxSnippetChars: number;
  minRelevanceScore: number;
  summarizeThreshold: number;
}

export const DEFAULT_RETRIEVAL_CONFIG: RetrievalConfig = {
  maxCurrentMessages: 8,
  maxCrossMessages: 4,
  maxSnippetChars: 260,
  minRelevanceScore: 0.16,
  summarizeThreshold: 12,
};

export interface RetrievedEpisode {
  id: string;
  conversationId: string;
  conversationTitle: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  score: number;
  reasons: string[];
}

export interface EpisodicRetrievalResult {
  continuityDetected: boolean;
  expandedConcepts: string[];
  currentMessages: ChatMessageRecord[];
  crossConversationEpisodes: RetrievedEpisode[];
  relevantSummaries: Array<{ id: string; title: string; summary: string }>;
}

const PT_STOPWORDS = new Set([
  "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
  "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "sob", "sobre",
  "e", "ou", "mas", "que", "qual", "quais", "quem", "onde", "como", "quando",
  "quanto", "quanta", "quantos", "quantas", "eu", "tu", "ele", "ela", "nos", "vos",
  "eles", "elas", "meu", "minha", "meus", "minhas", "seu", "sua", "seus", "suas",
  "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas", "isso",
  "isto", "aquilo", "aquele", "aquela", "estou", "esta", "estava", "era", "foi",
  "ser", "ter", "tem", "tinha", "fazer", "faz", "ainda", "ja", "mais", "muito",
  "nao", "sim", "se", "ao", "aos", "a", "pelo", "pela", "sobre", "entre", "ate",
]);

const CONTINUITY_PATTERNS: RegExp[] = [
  /\b(isso|isto|aquilo|disso|nisso|desse|dessa|deste|desta)\b/i,
  /\b(ele|ela|eles|elas|dele|dela|deles|delas|nele|nela)\b/i,
  /\b(como falamos|anteriormente|antes|acima|mesmo assunto|sobre o mesmo)\b/i,
  /^(e |mas |entao |e quanto|e sobre|por que|como assim)/i,
];

function normalizeText(text: string): string {
  return text
    .trim()
    .toLocaleLowerCase("pt-BR")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

function tokenize(text: string): string[] {
  const norm = normalizeText(text);
  return norm
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length >= 2 && !PT_STOPWORDS.has(t));
}

function stemToken(token: string): string {
  if (token.length <= 4) return token;
  return token.slice(0, Math.min(token.length, 5));
}

function bigrams(text: string): Set<string> {
  const s = ` ${normalizeText(text)} `;
  const out = new Set<string>();
  for (let i = 0; i < s.length - 1; i++) {
    out.add(s.slice(i, i + 2));
  }
  return out;
}

function diceSimilarity(a: string, b: string): number {
  const ba = bigrams(a);
  const bb = bigrams(b);
  if (ba.size === 0 || bb.size === 0) return 0;
  let inter = 0;
  for (const g of ba) {
    if (bb.has(g)) inter++;
  }
  return (2 * inter) / (ba.size + bb.size);
}

/**
 * Detecta referências contextuais / anafóricas ("isso", "ele", "ela", "como falamos...").
 */
export function detectContextualContinuity(message: string): boolean {
  const norm = normalizeText(message);
  return CONTINUITY_PATTERNS.some((re) => re.test(norm));
}

/**
 * Expande os conceitos da consulta atual com conceitos das mensagens recentes
 * da mesma conversa quando há continuidade contextual.
 */
export function expandQueryWithRecentContext(
  store: BrainStore,
  conversationId: string,
  message: string,
  extractedConcepts: string[]
): { continuityDetected: boolean; expandedConcepts: string[] } {
  const continuityDetected = detectContextualContinuity(message);
  if (!continuityDetected) {
    return { continuityDetected: false, expandedConcepts: extractedConcepts };
  }

  const recent = store.getConversationMessages(conversationId, 4);
  const merged = new Set<string>(extractedConcepts);
  for (const m of recent) {
    for (const c of m.concepts) {
      merged.add(c);
    }
    if (m.concepts.length === 0) {
      for (const tok of tokenize(m.content).slice(0, 4)) {
        merged.add(tok);
      }
    }
  }
  return {
    continuityDetected: true,
    expandedConcepts: [...merged].slice(0, 12),
  };
}

function truncateSnippet(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars - 3).trim()}...`;
}

/**
 * Recuperação contextual combinando:
 * A. Recência
 * B. Similaridade lexical/conceitual/bigrama
 * C. Continuidade contextual
 * D. Recuperação específica entre conversas anteriores
 */
export function retrieveEpisodicContext(
  store: BrainStore,
  params: {
    conversationId: string;
    currentMessageId?: string;
    query: string;
    queryConcepts: string[];
    neuralAssociatedConcepts?: string[];
  },
  partialConfig: Partial<RetrievalConfig> = {}
): EpisodicRetrievalResult {
  const cfg: RetrievalConfig = { ...DEFAULT_RETRIEVAL_CONFIG, ...partialConfig };

  const allCurrent = store.getConversationMessages(
    params.conversationId,
    cfg.maxCurrentMessages + 2
  );
  const currentFiltered = allCurrent
    .filter((m) => m.id !== params.currentMessageId)
    .slice(-cfg.maxCurrentMessages);

  const continuityDetected = detectContextualContinuity(params.query);
  const expandedConceptSet = new Set<string>([
    ...params.queryConcepts,
    ...(params.neuralAssociatedConcepts ?? []),
  ]);

  if (continuityDetected) {
    for (const m of currentFiltered.slice(-3)) {
      for (const c of m.concepts) expandedConceptSet.add(c);
    }
  }

  const expandedConcepts = [...expandedConceptSet];
  const queryTokens = new Set(tokenize(params.query).map(stemToken));
  for (const c of expandedConcepts) {
    for (const t of tokenize(c)) queryTokens.add(stemToken(t));
  }

  const candidates = store.getRecentMessagesAcrossConversations(
    params.conversationId,
    250
  );
  const nowMs = Date.now();
  const scored: RetrievedEpisode[] = [];

  for (const cand of candidates) {
    // Respostas geradas pelo assistente não são evidência factual para recuperação episódica.
    if (cand.role !== "user") continue;
    const reasons: string[] = [];
    const candTokens = new Set(tokenize(cand.content).map(stemToken));
    for (const c of cand.concepts) {
      for (const t of tokenize(c)) candTokens.add(stemToken(t));
    }

    let overlapCount = 0;
    for (const qt of queryTokens) {
      if (candTokens.has(qt)) overlapCount++;
    }
    const tokenScore =
      queryTokens.size > 0 ? overlapCount / Math.sqrt(queryTokens.size * Math.max(1, candTokens.size)) : 0;

    // Similaridade de conceitos normalizados (incluindo conceitos associados pela rede neural)
    let conceptHits = 0;
    const candNormConcepts = cand.concepts.map((c) => normalizeText(c));
    for (const qc of expandedConcepts) {
      const nqc = normalizeText(qc);
      if (
        candNormConcepts.some((cc) => cc === nqc || cc.includes(nqc) || nqc.includes(cc)) ||
        normalizeText(cand.content).includes(nqc)
      ) {
        conceptHits++;
      }
    }
    const conceptScore =
      expandedConcepts.length > 0 ? Math.min(1, conceptHits / Math.min(3, expandedConcepts.length)) : 0;

    const charSim = diceSimilarity(params.query, cand.content);

    // Recência (decaimento suave ao longo de 30 dias)
    const ageDays = Math.max(0, (nowMs - Date.parse(cand.timestamp)) / (1000 * 60 * 60 * 24));
    const recencyScore = Math.exp(-ageDays / 30);

    // Prioriza declarações explícitas do usuário sobre respostas do assistente
    const roleBoost = cand.role === "user" ? 1.15 : 0.9;

    const semanticPart = Math.max(tokenScore, charSim * 0.85, conceptScore * 0.95);
    if (semanticPart < 0.08 && conceptHits === 0) continue;

    const totalScore =
      (semanticPart * 0.62 + conceptScore * 0.28 + recencyScore * 0.1) * roleBoost;

    if (totalScore < cfg.minRelevanceScore) continue;

    if (tokenScore > 0.15 || charSim > 0.2) reasons.push("similarity");
    if (conceptHits > 0) reasons.push("concept_match");
    if (recencyScore > 0.7) reasons.push("recency");
    if (continuityDetected) reasons.push("continuity");

    scored.push({
      id: cand.id,
      conversationId: cand.conversation_id,
      conversationTitle: cand.conversation_title,
      role: cand.role,
      content: truncateSnippet(cand.content, cfg.maxSnippetChars),
      timestamp: cand.timestamp,
      score: Number(totalScore.toFixed(4)),
      reasons,
    });
  }

  scored.sort((a, b) => b.score - a.score);
  const crossConversationEpisodes = scored.slice(0, cfg.maxCrossMessages);

  // Resumos relevantes de conversas antigas
  const conversations = store.listConversations(25);
  const relevantSummaries = conversations
    .filter((c) => {
      if (!c.summary) return false;
      if (c.id === params.conversationId) return true;
      return crossConversationEpisodes.some((ep) => ep.conversationId === c.id);
    })
    .slice(0, 3)
    .map((c) => ({ id: c.id, title: c.title, summary: c.summary }));

  return {
    continuityDetected,
    expandedConcepts,
    // Histórico da conversa só entra no prompt quando a mensagem depende de continuidade
    // anafórica explícita. Perguntas autossuficientes não devem receber respostas anteriores.
    currentMessages: continuityDetected ? currentFiltered : [],
    crossConversationEpisodes,
    relevantSummaries,
  };
}

/**
 * Atualiza o resumo da conversa quando o histórico ultrapassa o limite configurado,
 * preservando os fatos ditos pelo usuário de forma compacta.
 */
export function maybeUpdateConversationSummary(
  store: BrainStore,
  conversation: ConversationRecord,
  cfg: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG
): void {
  const all = store.getConversationMessages(conversation.id, 300);
  if (all.length <= cfg.summarizeThreshold) return;

  const older = all.slice(0, all.length - cfg.maxCurrentMessages);
  const userFacts = older
    .filter((m) => m.role === "user")
    .slice(-8)
    .map((m) => `- ${truncateSnippet(m.content, 110)}`);

  if (userFacts.length > 0) {
    const summary = `Tópicos anteriores do usuário:\n${userFacts.join("\n")}`;
    store.updateConversationSummary(conversation.id, summary);
  }
}

/**
 * Consolida o contexto compacto para o Qwen separando explicitamente:
 * - Histórico literal da conversa atual
 * - Histórico literal recuperado de conversas anteriores
 * - Resumos disponíveis
 * - Memória neural associativa (não literal)
 */
export function buildPromptContext(params: {
  episodic: EpisodicRetrievalResult;
  activatedNeurons: Array<{ label: string; activation: number }>;
  predictedAssociations: Array<{ label: string; activation: number }>;
}): string {
  const sections: string[] = [];

  if (params.episodic.currentMessages.length > 0) {
    const lines = params.episodic.currentMessages.map(
      (m) =>
        `[${m.role === "user" ? "USUÁRIO" : "ASSISTENTE"}] ${truncateSnippet(m.content, 260)}`
    );
    sections.push(`[HISTÓRICO LITERAL — CONVERSA ATUAL]\n${lines.join("\n")}`);
  } else {
    sections.push("[HISTÓRICO LITERAL — CONVERSA ATUAL]\n(início da conversa)");
  }

  if (params.episodic.crossConversationEpisodes.length > 0) {
    const lines = params.episodic.crossConversationEpisodes.map(
      (ep) =>
        `[Conversa "${ep.conversationTitle}" · ${ep.timestamp.slice(0, 10)} · ${
          ep.role === "user" ? "USUÁRIO" : "ASSISTENTE"
        } · score=${ep.score}] ${ep.content}`
    );
    sections.push(`[HISTÓRICO LITERAL — CONVERSAS ANTERIORES]\n${lines.join("\n")}`);
  }

  if (params.episodic.relevantSummaries.length > 0) {
    const lines = params.episodic.relevantSummaries.map(
      (s) => `[Resumo "${s.title}"] ${s.summary}`
    );
    sections.push(`[RESUMO DE CONVERSAS]\n${lines.join("\n")}`);
  }

  const neuralLines: string[] = [];
  if (params.activatedNeurons.length > 0) {
    neuralLines.push(
      `Conceitos ativados: ${params.activatedNeurons
        .map((n) => `${n.label} (${n.activation.toFixed(2)})`)
        .join(", ")}`
    );
  }
  if (params.predictedAssociations.length > 0) {
    neuralLines.push(
      `Associações previstas: ${params.predictedAssociations
        .map((p) => `${p.label} (${p.activation.toFixed(2)})`)
        .join(", ")}`
    );
    neuralLines.push("Essas ativações são pistas associativas, não fatos verificados. Não afirme uma relação factual sem evidência explícita recuperada.");
  }
  if (neuralLines.length > 0) {
    sections.push(
      `[MEMÓRIA NEURAL ASSOCIATIVA — NÃO É CITAÇÃO LITERAL]\n${neuralLines.join("\n")}`
    );
  }

  return sections.join("\n\n");
}

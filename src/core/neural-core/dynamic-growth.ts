import type { ActivationType } from "./activation.js";
import { createNeuron, type Neuron, type NeuronKind } from "./neuron.js";
import { createSynapse, type Synapse } from "./synapse.js";

export interface DynamicGrowthConfig {
  maxNeurons: number;
  maxSynapses: number;
  initialWeight: number;
  defaultActivation: ActivationType;
  noveltyThreshold: number;
}

export const DEFAULT_GROWTH_CONFIG: DynamicGrowthConfig = {
  maxNeurons: 500,
  maxSynapses: 4000,
  initialWeight: 0.12,
  defaultActivation: "sigmoid",
  noveltyThreshold: 0.25,
};

const STOP_CONCEPTS = new Set([
  "coisa",
  "coisas",
  "assunto",
  "algo",
  "isso",
  "isto",
  "aquilo",
  "muito",
  "mais",
  "menos",
]);

const NON_CONCEPT_TOKENS = new Set([
  "e", "ou", "que", "quem", "qual", "quais", "como", "quando", "onde",
  "porque", "por que", "ser", "sao", "foi", "foram", "tem", "possui",
  "possuem", "produz", "produzem", "orbita", "orbitam", "gira", "giram",
  "brilha", "brilham", "ilumina", "iluminam", "fornece", "fornecem",
  "emite", "emitem", "gera", "geram", "contribui", "contribuem",
  "fica", "ficam", "esta", "estao", "estava", "estavam", "faz", "fazem",
  "mantem", "representa", "constitui", "pertence", "inclui", "contem",
  "se", "une", "unem", "chamado",
  "chamada", "conhecido", "conhecida", "localizado", "localizada",
  "composto", "composta", "formado", "formada", "um", "uma", "uns", "umas",
]);

/**
 * Bloqueia lixo de extração antes que vire estrutura persistente.
 * Aceita nomes e sintagmas nominais curtos em português; rejeita frases,
 * verbos/copulas e mistura acidental de alfabetos (ex.: "gás巨星").
 */
export function isPlausibleConceptLabel(label: string): boolean {
  const clean = label.trim();
  if (clean.length < 2 || clean.length > 64) return false;
  if (!/^[\p{Script=Latin}\p{M}\p{N}\s'’+#._:-]+$/u.test(clean)) return false;

  const tokens = clean
    .toLocaleLowerCase("pt-BR")
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .match(/[\p{L}\p{N}]+/gu) ?? [];

  while (tokens.length && ["o", "a", "os", "as", "um", "uma", "uns", "umas"].includes(tokens[0] ?? "")) {
    tokens.shift();
  }
  if (tokens.length === 0 || tokens.length > 5) return false;
  if (tokens.some((token) => NON_CONCEPT_TOKENS.has(token))) return false;

  return tokens.some((token) => /[\p{L}]/u.test(token));
}

/**
 * Canonicaliza rótulos para assimilação e recuperação.
 * Normaliza acentos, pontuação, artigos iniciais e plurais portugueses comuns.
 * Não usa similaridade aproximada nesta etapa para evitar fundir conceitos distintos.
 */
export function normalizeConceptLabel(text: string): string {
  const tokens = text
    .trim()
    .toLocaleLowerCase("pt-BR")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  while (tokens.length && ["o", "a", "os", "as", "um", "uma", "uns", "umas"].includes(tokens[0])) {
    tokens.shift();
  }

  const invariantTokens = new Set([
    "mais", "menos", "depois", "atras", "apos", "lapis", "onibus",
    "virus", "atlas", "status", "bonus", "ingles", "portugues",
    "frances", "japones", "holandes", "pais", "mes", "tres",
  ]);

  return tokens.map((token) => {
    if (token.length < 4 || invariantTokens.has(token)) return token;
    if (token.endsWith("oes") || token.endsWith("aes")) return token.slice(0, -3) + "ao";
    if (token.endsWith("ais")) return token.slice(0, -3) + "al";
    if (token.endsWith("eis")) return token.slice(0, -3) + "el";
    if (token.endsWith("ois")) return token.slice(0, -3) + "ol";
    if (token.endsWith("ns")) return token.slice(0, -2) + "m";
    if (token.endsWith("es") && token.length > 4) return token.slice(0, -2);
    if (token.endsWith("s") && token.length > 3) return token.slice(0, -1);
    return token;
  }).join(" ");
}

function normalizeConceptText(text: string): string {
  return normalizeConceptLabel(text);
}

function charBigrams(text: string): Set<string> {
  const s = ` ${text} `;
  const set = new Set<string>();
  for (let i = 0; i < s.length - 1; i++) {
    set.add(s.slice(i, i + 2));
  }
  return set;
}

/**
 * Calcula similaridade de Dice sobre bigramas normalizados (0 = distinto, 1 = idêntico).
 */
export function computeConceptSimilarity(a: string, b: string): number {
  const na = normalizeConceptText(a);
  const nb = normalizeConceptText(b);
  if (!na || !nb) return 0;
  if (na === nb) return 1;
  const ba = charBigrams(na);
  const bb = charBigrams(nb);
  let intersection = 0;
  for (const g of ba) {
    if (bb.has(g)) intersection++;
  }
  return (2 * intersection) / (ba.size + bb.size);
}

export function findNeuronByLabel(
  neurons: Neuron[],
  label: string
): Neuron | undefined {
  const normalized = normalizeConceptLabel(label);
  if (!normalized) return undefined;

  // Preserve exact-label preference when legacy networks contain duplicates.
  const exact = neurons.find((neuron) =>
    neuron.label.trim().toLocaleLowerCase("pt-BR") === label.trim().toLocaleLowerCase("pt-BR")
  );
  if (exact) return exact;

  const matches = neurons.filter((neuron) =>
    normalizeConceptLabel(neuron.label) === normalized
  );
  if (matches.length === 1) return matches[0];

  // Legacy duplicate labels can exist; choose the most important representative deterministically.
  return matches.sort((a, b) => b.importance - a.importance || a.created_at.localeCompare(b.created_at))[0];
}

/**
 * Criação dinâmica de neurônio quando surge um conceito relevante ainda não representado,
 * respeitando o limite configurável de neurônios.
 */
export function ensureConceptNeuron(
  neurons: Neuron[],
  label: string,
  config: Partial<DynamicGrowthConfig> = {},
  kind: NeuronKind = "concept"
): { neuron: Neuron | null; created: boolean; noveltyScore: number } {
  const clean = label.trim().slice(0, 64);
  const normalized = normalizeConceptText(clean);
  if (!clean || clean.length < 2 || STOP_CONCEPTS.has(normalized) || !isPlausibleConceptLabel(clean)) {
    return { neuron: null, created: false, noveltyScore: 0 };
  }

  const existing = findNeuronByLabel(neurons, clean);
  if (existing) {
    existing.importance = Math.min(1, existing.importance + 0.05);
    return { neuron: existing, created: false, noveltyScore: 0 };
  }

  // Critério de novidade: verifica se já existe conceito altamente similar (ex.: plural/variação)
  const noveltyThreshold =
    config.noveltyThreshold ?? DEFAULT_GROWTH_CONFIG.noveltyThreshold;
  let bestMatch: Neuron | null = null;
  let bestSimilarity = 0;
  for (const n of neurons) {
    if (n.kind !== "concept") continue;
    const sim = computeConceptSimilarity(clean, n.label);
    if (sim > bestSimilarity) {
      bestSimilarity = sim;
      bestMatch = n;
    }
  }
  const noveltyScore = 1 - bestSimilarity;
  if (bestMatch && noveltyScore < noveltyThreshold) {
    bestMatch.importance = Math.min(1, bestMatch.importance + 0.03);
    return { neuron: bestMatch, created: false, noveltyScore };
  }

  const maxNeurons = config.maxNeurons ?? DEFAULT_GROWTH_CONFIG.maxNeurons;
  if (neurons.length >= maxNeurons) {
    return { neuron: null, created: false, noveltyScore };
  }

  const neuron = createNeuron({
    label: clean,
    kind,
    bias: 0,
    activationFn: config.defaultActivation ?? DEFAULT_GROWTH_CONFIG.defaultActivation,
    importance: 0.4,
  });
  neurons.push(neuron);
  return { neuron, created: true, noveltyScore };
}

/**
 * Criação dinâmica de sinapse direcional quando existem evidências de associação,
 * respeitando o limite configurável de sinapses.
 */
export function ensureAssociativeSynapse(
  synapses: Synapse[],
  source: Neuron,
  target: Neuron,
  config: Partial<DynamicGrowthConfig> = {}
): { synapse: Synapse | null; created: boolean } {
  if (source.id === target.id) return { synapse: null, created: false };

  const existing = synapses.find(
    (s) => s.source_id === source.id && s.target_id === target.id
  );
  if (existing) return { synapse: existing, created: false };

  const maxSynapses = config.maxSynapses ?? DEFAULT_GROWTH_CONFIG.maxSynapses;
  if (synapses.length >= maxSynapses) {
    // Antes de recusar crescimento, libere espaço removendo apenas a aresta
    // associativa candidata mais fraca. Arestas factuais explícitas e
    // evidências duráveis nunca são alvo de eviction automática.
    let evictionIndex = -1;
    let evictionWeight = Number.POSITIVE_INFINITY;
    for (let index = 0; index < synapses.length; index += 1) {
      const candidate = synapses[index];
      const hasAssociativeEvidence = candidate.changeHistory.some((entry) =>
        entry.reason.startsWith("association:")
      );
      const hasExplicitEvidence = candidate.changeHistory.some((entry) =>
        entry.reason.startsWith("explicit_relation:")
      );
      if (!hasAssociativeEvidence || hasExplicitEvidence || (candidate.knowledgeEvidence?.length ?? 0) > 0) {
        continue;
      }
      const candidateStrength = Math.abs(candidate.weight);
      if (candidateStrength < evictionWeight) {
        evictionWeight = candidateStrength;
        evictionIndex = index;
      }
    }
    if (evictionIndex >= 0) {
      synapses.splice(evictionIndex, 1);
    } else {
      return { synapse: null, created: false };
    }
  }

  const synapse = createSynapse({
    source_id: source.id,
    target_id: target.id,
    weight: config.initialWeight ?? DEFAULT_GROWTH_CONFIG.initialWeight,
  });
  synapses.push(synapse);
  return { synapse, created: true };
}

/**
 * Remove apenas neurônios de conceito isolados e de baixa importância.
 * Nunca remove neurônios importantes ou estruturais apenas por inatividade temporária.
 */
export function pruneUnimportantIsolatedNeurons(
  neurons: Neuron[],
  synapses: Synapse[],
  minImportanceToProtect = 0.35
): { remaining: Neuron[]; removedCount: number } {
  const connectedIds = new Set<string>();
  for (const s of synapses) {
    connectedIds.add(s.source_id);
    connectedIds.add(s.target_id);
  }

  const remaining = neurons.filter((n) => {
    if (n.kind !== "concept") return true;
    if (connectedIds.has(n.id)) return true;
    if (n.importance >= minImportanceToProtect) return true;
    return false;
  });

  return {
    remaining,
    removedCount: neurons.length - remaining.length,
  };
}

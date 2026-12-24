import type { Neuron } from "./neuron.js";
import type { Synapse } from "./synapse.js";
import { normalizeConceptLabel } from "./dynamic-growth.js";

export interface EvidenceExperience {
  id: string;
  input: string;
  concepts: string[];
}

export interface KnowledgeFact {
  subject: string;
  relation: string;
  object: string;
  evidenceCount: number;
  confidence: number;
  weight: number;
  evidenceIds: string[];
}

export interface KnowledgePattern {
  subject?: string;
  relation?: string;
  object?: string;
  minEvidence?: number;
}


function normalize(value: string): string {
  return normalizeConceptLabel(value);
}

export function normalizeEvidenceTerm(value: string): string {
  return normalize(value);
}

function hasWholePhrase(text: string, phrase: string): boolean {
  const haystack = ` ${normalize(text)} `;
  const needle = normalize(phrase);
  return needle.length > 1 && haystack.includes(` ${needle} `);
}

/**
 * AtomSpace-inspired query layer: match typed (subject, predicate, object)
 * patterns against facts with traceable source experiences.
 * It is deliberately a small static matcher, not a MeTTa interpreter.
 */
export function queryKnowledgeFacts(
  neurons: Neuron[],
  synapses: Synapse[],
  experiences: EvidenceExperience[],
  pattern: KnowledgePattern = {},
  limit = 100
): KnowledgeFact[] {
  const labels = new Map(neurons.map((neuron) => [neuron.id, neuron.label]));
  const experienceById = new Map(experiences.map((experience) => [experience.id, experience]));
  const subjectFilter = pattern.subject ? normalize(pattern.subject) : "";
  const relationFilter = pattern.relation ? normalize(pattern.relation) : "";
  const objectFilter = pattern.object ? normalize(pattern.object) : "";
  const grouped = new Map<string, {
    subject: string; relation: string; object: string;
    evidenceIds: Set<string>; confidences: number[]; weight: number;
  }>();

  for (const synapse of synapses) {
    const subject = labels.get(synapse.source_id);
    const object = labels.get(synapse.target_id);
    if (!subject || !object) continue;
    if (subjectFilter && normalize(subject) !== subjectFilter) continue;
    if (objectFilter && normalize(object) !== objectFilter) continue;

    for (const entry of synapse.knowledgeEvidence ?? []) {
      if (!entry.relationType || entry.evidenceSource !== "user" || !entry.sourceExperienceId) continue;
      const experience = experienceById.get(entry.sourceExperienceId);
      // The durable user excerpt remains the source of truth even after the
      // corresponding episodic record ages out of the bounded experience table.
      const excerpt = entry.evidenceText;
      if (!excerpt) continue;
      if (experience && !experience.input.includes(excerpt)) continue;
      if (!hasWholePhrase(excerpt, subject) || !hasWholePhrase(excerpt, object)) continue;
      if (relationFilter && normalize(entry.relationType) !== relationFilter) continue;

      const key = `${normalize(subject)}::${normalize(entry.relationType)}::${normalize(object)}`;
      const fact = grouped.get(key) ?? {
        subject, relation: entry.relationType, object,
        evidenceIds: new Set<string>(), confidences: [], weight: synapse.weight,
      };
      fact.evidenceIds.add(entry.sourceExperienceId);
      if (typeof entry.confidence === "number" && Number.isFinite(entry.confidence)) {
        fact.confidences.push(Math.max(0, Math.min(1, entry.confidence)));
      }
      grouped.set(key, fact);
    }
  }

  return [...grouped.values()]
    .map((fact) => ({
      subject: fact.subject,
      relation: fact.relation,
      object: fact.object,
      evidenceCount: fact.evidenceIds.size,
      confidence: fact.confidences.length
        ? fact.confidences.reduce((sum, value) => sum + value, 0) / fact.confidences.length
        : 0,
      weight: fact.weight,
      evidenceIds: [...fact.evidenceIds],
    }))
    .filter((fact) => fact.evidenceCount >= Math.max(1, pattern.minEvidence ?? 1))
    .sort((a, b) => b.evidenceCount - a.evidenceCount || b.confidence - a.confidence)
    .slice(0, Math.max(1, Math.min(500, limit)));
}

export interface PerceptualFeature {
  relation: string;
  target: string;
  /** Independent feature stream, e.g. shape, function, material, context. */
  channel?: string;
  weight?: number;
}

function inferFeatureChannel(relation: string): string {
  const value = normalize(relation);
  if (/cor|forma|formato|material|textura|aparencia|tamanho/.test(value)) return "appearance";
  if (/parte|componente|estrutura|caracteristica|composicao/.test(value)) return "structure";
  if (/funcao|serve|utilizado|usa|permite/.test(value)) return "function";
  if (/habitat|vive|local|ambiente|contexto/.test(value)) return "context";
  return value;
}

export interface FeatureChannelEvidence {
  channel: string;
  matched: number;
  observed: number;
  modelled: number;
  score: number;
}

export interface ObjectEvidenceCandidate {
  object: string;
  score: number;
  confidence: number;
  evidenceCount: number;
  matchedFeatures: PerceptualFeature[];
  missingFeatures: PerceptualFeature[];
  channels: FeatureChannelEvidence[];
}

/**
 * Monty-inspired symbolic recognition: each feature channel evaluates candidates
 * independently, then channel evidence is combined. No image model or geometry is used.
 */
export function recognizeWithEvidence(
  neurons: Neuron[],
  synapses: Synapse[],
  experiences: EvidenceExperience[],
  observed: PerceptualFeature[],
  options: { topK?: number; minScore?: number } = {}
): ObjectEvidenceCandidate[] {
  const facts = queryKnowledgeFacts(neurons, synapses, experiences, {}, 5000);
  const byObject = new Map<string, KnowledgeFact[]>();
  for (const fact of facts) {
    const list = byObject.get(fact.subject) ?? [];
    list.push(fact);
    byObject.set(fact.subject, list);
  }

  const cleanObserved = [...new Map(observed
    .filter((feature) => feature.relation.trim() && feature.target.trim())
    .map((feature) => [
      `${normalize(feature.relation)}::${normalize(feature.target)}::${normalize(feature.channel ?? inferFeatureChannel(feature.relation))}`,
      feature,
    ] as const)).values()];
  if (!cleanObserved.length) return [];

  const observedChannels = new Map<string, PerceptualFeature[]>();
  for (const feature of cleanObserved) {
    const channel = normalize(feature.channel ?? inferFeatureChannel(feature.relation));
    const list = observedChannels.get(channel) ?? [];
    list.push(feature);
    observedChannels.set(channel, list);
  }

  const results: ObjectEvidenceCandidate[] = [];
  for (const [object, modelFacts] of byObject) {
    const modelFeatures: PerceptualFeature[] = modelFacts.map((fact) => ({
      relation: fact.relation,
      target: fact.object,
      channel: inferFeatureChannel(fact.relation),
      weight: Math.max(0.05, fact.confidence || 0.5),
    }));
    const modelByChannel = new Map<string, PerceptualFeature[]>();
    for (const feature of modelFeatures) {
      const channel = normalize(feature.channel ?? inferFeatureChannel(feature.relation));
      const list = modelByChannel.get(channel) ?? [];
      list.push(feature);
      modelByChannel.set(channel, list);
    }

    const matchedFeatures: PerceptualFeature[] = [];
    const missingFeatures: PerceptualFeature[] = [];
    const channels: FeatureChannelEvidence[] = [];
    let weightedScore = 0;
    let channelWeight = 0;

    for (const [channel, observedInChannel] of observedChannels) {
      const modelInChannel = modelByChannel.get(channel) ?? [];
      const observedKeys = new Set(observedInChannel.map((f) =>
        `${normalize(f.relation)}::${normalize(f.target)}`
      ));
      const matchedPairs = observedInChannel.flatMap((observedFeature) => {
        const key = `${normalize(observedFeature.relation)}::${normalize(observedFeature.target)}`;
        const modelFeature = modelInChannel.find((candidate) =>
          `${normalize(candidate.relation)}::${normalize(candidate.target)}` === key
        );
        return modelFeature ? [{ observedFeature, modelFeature }] : [];
      });
      const matched = matchedPairs.map((pair) => pair.observedFeature);
      const missing = modelInChannel.filter((feature) =>
        !observedKeys.has(`${normalize(feature.relation)}::${normalize(feature.target)}`)
      );
      const observedWeight = observedInChannel.reduce((sum, feature) => sum + Math.max(0.05, feature.weight ?? 1), 0);
      const modelWeight = modelInChannel.reduce((sum, feature) => sum + Math.max(0.05, feature.weight ?? 1), 0);
      const matchedWeight = matchedPairs.reduce((sum, pair) =>
        sum + Math.min(
          Math.max(0.05, pair.observedFeature.weight ?? 1),
          Math.max(0.05, pair.modelFeature.weight ?? 1)
        ), 0
      );
      const precision = matchedWeight / Math.max(0.05, observedWeight);
      const recall = matchedWeight / Math.max(0.05, modelWeight);
      const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
      const weight = observedWeight;
      weightedScore += f1 * weight;
      channelWeight += weight;
      matchedFeatures.push(...matched);
      missingFeatures.push(...missing);
      channels.push({
        channel, matched: matched.length,
        observed: observedInChannel.length,
        modelled: modelInChannel.length,
        score: f1,
      });
    }

    const score = channelWeight ? weightedScore / channelWeight : 0;
    if (matchedFeatures.length) {
      const supportingFacts = modelFacts.filter((fact) =>
        matchedFeatures.some((feature) =>
          normalize(feature.relation) === normalize(fact.relation) &&
          normalize(feature.target) === normalize(fact.object)
        )
      );
      const evidenceIds = new Set(supportingFacts.flatMap((fact) => fact.evidenceIds));
      const confidence = supportingFacts.length
        ? supportingFacts.reduce((sum, fact) => sum + fact.confidence, 0) / supportingFacts.length
        : 0;
      results.push({
        object, score, confidence, evidenceCount: evidenceIds.size,
        matchedFeatures, missingFeatures, channels,
      });
    }
  }

  return results
    .filter((candidate) => candidate.score >= (options.minScore ?? 0))
    .sort((a, b) => b.score - a.score || b.evidenceCount - a.evidenceCount)
    .slice(0, Math.max(1, Math.min(20, options.topK ?? 5)));
}

export interface StructuralEvolutionPreview {
  pruneCandidates: Array<{ synapseId: string; source: string; target: string; weight: number; uses: number; evidenceCount: number }>;
  regrowthCandidates: Array<{ concepts: [string, string]; coOccurrenceCount: number }>;
  mutated: false;
  warning: string;
}

/**
 * BrainCog-inspired structural-development preview.
 * Repeatedly unsupported/unused edges become prune candidates; recurring co-occurrence
 * can suggest a connection for later review, but never becomes a fact or edge here.
 */
export function previewStructuralEvolution(
  neurons: Neuron[],
  synapses: Synapse[],
  experiences: EvidenceExperience[],
  options: { maxWeight?: number; maxUses?: number; minCoOccurrences?: number; minAgeDays?: number; protectImportance?: number } = {}
): StructuralEvolutionPreview {
  const neuronById = new Map(neurons.map((neuron) => [neuron.id, neuron]));
  const facts = queryKnowledgeFacts(neurons, synapses, experiences, {}, 5000);
  const evidenceByEdge = new Map<string, number>();
  for (const fact of facts) {
    const source = neurons.find((neuron) => normalize(neuron.label) === normalize(fact.subject));
    const target = neurons.find((neuron) => normalize(neuron.label) === normalize(fact.object));
    if (source && target) evidenceByEdge.set(`${source.id}->${target.id}`, fact.evidenceCount);
  }
  const minAgeMs = Math.max(0, options.minAgeDays ?? 7) * 24 * 60 * 60 * 1000;
  const now = Date.now();
  const protectImportance = options.protectImportance ?? 0.7;
  const pruneCandidates = synapses.flatMap((synapse) => {
    const source = neuronById.get(synapse.source_id);
    const target = neuronById.get(synapse.target_id);
    if (!source || !target) return [];
    const evidenceCount = evidenceByEdge.get(`${source.id}->${target.id}`) ?? 0;
    const age = now - Date.parse(synapse.updated_at);
    if (source.importance >= protectImportance || target.importance >= protectImportance) return [];
    if (Math.abs(synapse.weight) > (options.maxWeight ?? 0.02)) return [];
    if (synapse.uses > (options.maxUses ?? 1) || evidenceCount > 1) return [];
    if (!Number.isFinite(age) || age < minAgeMs) return [];
    return [{
      synapseId: synapse.id, source: source.label, target: target.label,
      weight: synapse.weight, uses: synapse.uses, evidenceCount,
    }];
  });

  const existingPairs = new Set(synapses.flatMap((synapse) => [
    `${synapse.source_id}::${synapse.target_id}`,
    `${synapse.target_id}::${synapse.source_id}`,
  ]));
  const coOccurrences = new Map<string, { labels: [string, string]; count: number }>();
  for (const experience of experiences) {
    const ids = [...new Set(experience.concepts)]
      .map((label) => neurons.find((neuron) => normalize(neuron.label) === normalize(label))?.id)
      .filter((id): id is string => Boolean(id));
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        const a = ids[i], b = ids[j];
        if (existingPairs.has(`${a}::${b}`)) continue;
        const key = [a, b].sort().join("::");
        const item = coOccurrences.get(key) ?? {
          labels: [neuronById.get(a)!.label, neuronById.get(b)!.label],
          count: 0,
        };
        item.count++;
        coOccurrences.set(key, item);
      }
    }
  }
  const regrowthCandidates = [...coOccurrences.values()]
    .filter((item) => item.count >= Math.max(2, options.minCoOccurrences ?? 3))
    .map((item) => ({ concepts: item.labels, coOccurrenceCount: item.count }))
    .sort((a, b) => b.coOccurrenceCount - a.coOccurrenceCount)
    .slice(0, 100);

  return {
    pruneCandidates,
    regrowthCandidates,
    mutated: false,
    warning: "Prévia sem mutação: coocorrência gera apenas candidatos, nunca fatos; poda e regeneração exigem validação independente.",
  };
}

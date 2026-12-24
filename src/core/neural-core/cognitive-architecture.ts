import type { Neuron } from "./neuron.js";
import { recordSynapseChange, type EvidenceSource, type Synapse } from "./synapse.js";

export interface KnowledgeAtom {
  id: string;
  name: string;
  kind: string;
}

export interface KnowledgeLink {
  id: string;
  sourceId: string;
  targetId: string;
  relation: string;
  weight: number;
  evidenceCount: number;
  confidence: number;
}

/** Hyperon/AtomSpace-inspired typed projection over the existing neural graph. */
export function projectKnowledgeGraph(
  neurons: Neuron[],
  synapses: Synapse[],
  experiences?: Array<{ id: string; input: string }>
): { atoms: KnowledgeAtom[]; links: KnowledgeLink[] } {
  const atoms = neurons.map((neuron) => ({
    id: neuron.id,
    name: neuron.label,
    kind: neuron.kind,
  }));
  const links: KnowledgeLink[] = [];
  const neuronById = new Map(neurons.map((neuron) => [neuron.id, neuron]));
  const experienceById = experiences
    ? new Map(experiences.map((experience) => [experience.id, experience.input]))
    : null;
  for (const synapse of synapses) {
    const source = neuronById.get(synapse.source_id)?.label;
    const target = neuronById.get(synapse.target_id)?.label;
    if (!source || !target) continue;
    const grouped = new Map<string, NonNullable<Synapse["knowledgeEvidence"]>>();
    for (const entry of synapse.knowledgeEvidence ?? []) {
      if (!entry.relationType || entry.evidenceSource !== "user") continue;
      const excerpt = entry.evidenceText;
      if (!excerpt) continue;
      if (experienceById && entry.sourceExperienceId) {
        const input = experienceById.get(entry.sourceExperienceId);
        if (input && !input.includes(excerpt)) continue;
      }
      const sourcePhrase = ` ${normalizeKnowledgeLabel(source)} `;
      const targetPhrase = ` ${normalizeKnowledgeLabel(target)} `;
      const evidencePhrase = ` ${normalizeKnowledgeLabel(excerpt)} `;
      if (!evidencePhrase.includes(sourcePhrase) || !evidencePhrase.includes(targetPhrase)) continue;
      const group = grouped.get(entry.relationType) ?? [];
      group.push(entry);
      grouped.set(entry.relationType, group);
    }
    for (const [relation, evidence] of grouped) {
      const uniqueEvidence = new Set(
        evidence.map((entry) => entry.sourceExperienceId).filter(Boolean)
      );
      const confidenceValues = evidence
        .map((entry) => entry.confidence)
        .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
      links.push({
        id: `${synapse.id}:${relation}`,
        sourceId: synapse.source_id,
        targetId: synapse.target_id,
        relation,
        weight: synapse.weight,
        evidenceCount: uniqueEvidence.size || evidence.length,
        confidence: confidenceValues.length
          ? confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length
          : 0.5,
      });
    }
  }
  return { atoms, links };
}



export interface SubjectRelationEvidence {
  subject: string;
  relation: string;
  object: string;
  evidenceCount: number;
  confidence: number;
  weight: number;
}

/** Recupera fatos direcionais explicitamente registrados para cada sujeito. */
export function findRelationsForSubjects(
  neurons: Neuron[],
  synapses: Synapse[],
  subjectLabels: string[],
  evidenceInputs?: ReadonlyMap<string, string>
): SubjectRelationEvidence[] {
  const requested = [...new Set(subjectLabels.map(normalizeKnowledgeLabel).filter(Boolean))];
  const neuronById = new Map(neurons.map((neuron) => [neuron.id, neuron]));
  const subjects = requested.map((label) =>
    neurons.find((neuron) => normalizeKnowledgeLabel(neuron.label) === label)
  ).filter((subject): subject is Neuron => Boolean(subject));
  const results: SubjectRelationEvidence[] = [];

  for (const subject of subjects) {
    const facts = new Map<string, {
      relation: string; object: string; confidence: number[];
      evidenceIds: Set<string>; weight: number;
    }>();
    for (const synapse of synapses) {
      if (synapse.source_id !== subject.id) continue;
      const target = neuronById.get(synapse.target_id);
      if (!target) continue;
      const eligibleEntries = (synapse.knowledgeEvidence ?? []).filter((entry) => {
        if (!entry.relationType || entry.evidenceSource !== "user") return false;
        if (!entry.sourceExperienceId) return false;
        const input = evidenceInputs?.get(entry.sourceExperienceId);
        const excerpt = entry.evidenceText;
        if (!excerpt || (input && !input.includes(excerpt))) return false;
        const sourceText = ` ${normalizeKnowledgeLabel(excerpt)} `;
        const sourceLabel = ` ${normalizeKnowledgeLabel(subject.label)} `;
        const targetLabel = ` ${normalizeKnowledgeLabel(target.label)} `;
        return sourceText.includes(sourceLabel) && sourceText.includes(targetLabel);
      });
      const relationTypes = new Set(
        eligibleEntries.map((entry) => entry.relationType).filter((value): value is string => Boolean(value))
      );
      for (const relation of relationTypes) {
        const key = `${normalizeRelationLabel(relation)}::${normalizeKnowledgeLabel(target.label)}`;
        const fact = facts.get(key) ?? {
          relation, object: target.label, confidence: [], evidenceIds: new Set<string>(), weight: synapse.weight,
        };
        for (const entry of eligibleEntries) {
          if (entry.relationType !== relation) continue;
          if (typeof entry.confidence === "number" && Number.isFinite(entry.confidence)) fact.confidence.push(entry.confidence);
          if (entry.sourceExperienceId) fact.evidenceIds.add(entry.sourceExperienceId);
        }
        facts.set(key, fact);
      }
    }
    for (const fact of facts.values()) {
      results.push({
        subject: subject.label,
        relation: fact.relation,
        object: fact.object,
        evidenceCount: fact.evidenceIds.size || 1,
        confidence: fact.confidence.length
          ? fact.confidence.reduce((sum, value) => sum + value, 0) / fact.confidence.length
          : 0,
        weight: fact.weight,
      });
    }
  }
  return results.sort((a, b) => a.subject.localeCompare(b.subject) || b.confidence - a.confidence);
}

export interface SharedRelationEvidence {
  subjects: string[];
  relation: string;
  object: string;
  evidenceCount: number;
  confidence: number;
  weight: number;
}

function normalizeKnowledgeLabel(value: string): string {
  const normalized = value.trim().toLocaleLowerCase("pt-BR")
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, " ").trim();
  const tokens = normalized.split(/\s+/);
  if (["o", "a", "os", "as", "um", "uma", "uns", "umas"].includes(tokens[0])) {
    tokens.shift();
  }
  return tokens.map((word) => {
    if (word.length < 4) return word;
    if (word.endsWith("oes")) return word.slice(0, -3) + "ao";
    if (word.endsWith("aes")) return word.slice(0, -3) + "ao";
    if (word.endsWith("ais")) return word.slice(0, -3) + "al";
    if (word.endsWith("eis")) return word.slice(0, -3) + "el";
    if (word.endsWith("ns")) return word.slice(0, -2) + "m";
    if (word.endsWith("es")) return word.slice(0, -2);
    if (word.endsWith("s")) return word.slice(0, -1);
    return word;
  }).join(" ");
}

function normalizeRelationLabel(value: string): string {
  const relation = normalizeKnowledgeLabel(value);
  // Aceita tanto o predicado isolado ("possui") quanto predicados com complemento.
  const canonical = relation
    .replace(/^(possui|apresenta|contem)(?=\s|$)/, "tem")
    .replace(/^e (um|uma)$/, "e um tipo de")
    .trim();
  return canonical === "tem" ? "tem caracteristica" : canonical;
}

/**
 * Encontra propriedades que todos os sujeitos consultados compartilham.
 * Usa exclusivamente links direcionais com relationType explícito no histórico
 * sináptico; coocorrência e ativações não contam como evidência.
 */
export function findSharedRelations(
  neurons: Neuron[],
  synapses: Synapse[],
  subjectLabels: string[],
  evidenceInputs?: ReadonlyMap<string, string>
): SharedRelationEvidence[] {
  const requested = [...new Set(subjectLabels.map(normalizeKnowledgeLabel).filter(Boolean))];
  if (requested.length < 2) return [];
  const subjects = requested.map((label) =>
    neurons.find((neuron) => normalizeKnowledgeLabel(neuron.label) === label)
  );
  if (subjects.some((subject) => !subject)) return [];

  const facts = findRelationsForSubjects(neurons, synapses, subjects.map((subject) => subject!.label), evidenceInputs);
  const bySubject = new Map<string, Map<string, SubjectRelationEvidence>>();
  for (const fact of facts) {
    const subjectKey = normalizeKnowledgeLabel(fact.subject);
    const key = `${normalizeRelationLabel(fact.relation)}::${normalizeKnowledgeLabel(fact.object)}`;
    const subjectFacts = bySubject.get(subjectKey) ?? new Map<string, SubjectRelationEvidence>();
    if (!subjectFacts.has(key)) subjectFacts.set(key, fact);
    bySubject.set(subjectKey, subjectFacts);
  }

  const firstSubjectFacts = bySubject.get(normalizeKnowledgeLabel(subjects[0]!.label));
  if (!firstSubjectFacts) return [];
  const shared: SharedRelationEvidence[] = [];
  for (const [key, first] of firstSubjectFacts) {
    const matching = subjects.map((subject) =>
      bySubject.get(normalizeKnowledgeLabel(subject!.label))?.get(key)
    );
    if (matching.some((fact) => !fact)) continue;
    const complete = matching as SubjectRelationEvidence[];
    shared.push({
      subjects: subjects.map((subject) => subject!.label),
      relation: first.relation,
      object: first.object,
      evidenceCount: complete.reduce((sum, fact) => sum + fact.evidenceCount, 0),
      confidence: complete.reduce((sum, fact) => sum + fact.confidence, 0) / complete.length,
      weight: complete.reduce((sum, fact) => sum + fact.weight, 0) / complete.length,
    });
  }
  return shared.sort((a, b) => b.confidence - a.confidence || b.weight - a.weight);
}

export interface ObjectFeature {
  relation: string;
  target: string;
}

export interface ObjectRecognitionResult {
  object: string;
  score: number;
  matchedFeatures: ObjectFeature[];
  missingFeatures: ObjectFeature[];
}

/**
 * Thousand-Brains-inspired symbolic recognition: compare object feature/relation
 * sets. This is text/structure matching, not pixel vision or a cortical-column model.
 */
export function recognizeObjectByFeatures(
  neurons: Neuron[],
  synapses: Synapse[],
  observedFeatures: ObjectFeature[],
  topK = 5
): ObjectRecognitionResult[] {
  const labelById = new Map(neurons.map((neuron) => [neuron.id, neuron.label]));
  const featuresByObject = new Map<string, ObjectFeature[]>();
  for (const synapse of synapses) {
    const sourceLabel = labelById.get(synapse.source_id);
    const target = labelById.get(synapse.target_id);
    const object = sourceLabel;
    if (!sourceLabel || !target) continue;
    const relationTypes = new Set(
      (synapse.knowledgeEvidence ?? [])
        .filter((entry) => {
          if (entry.evidenceSource !== "user" || !entry.evidenceText) return false;
          const excerpt = ` ${normalizeKnowledgeLabel(entry.evidenceText)} `;
          return excerpt.includes(` ${normalizeKnowledgeLabel(sourceLabel)} `) &&
            excerpt.includes(` ${normalizeKnowledgeLabel(target)} `);
        })
        .map((entry) => entry.relationType)
        .filter(Boolean)
    );
    if (!target || !object) continue;
    const features = featuresByObject.get(object) ?? [];
    for (const relation of relationTypes) features.push({ relation, target });
    if (features.length > 0) featuresByObject.set(object, features);
  }
  const normalize = (value: string) => value.trim().toLocaleLowerCase("pt-BR");
  const uniqueObserved = [...new Map(observedFeatures.map((feature) => [
    `${normalize(feature.relation)}::${normalize(feature.target)}`,
    feature,
  ] as const)).values()];
  if (uniqueObserved.length === 0) return [];

  const results: ObjectRecognitionResult[] = [];
  for (const [object, modelFeatures] of featuresByObject) {
    const uniqueModel = [...new Map(modelFeatures.map((feature) => [
      `${normalize(feature.relation)}::${normalize(feature.target)}`,
      feature,
    ] as const)).values()];
    const modelKeys = new Set(uniqueModel.map((feature) =>
      `${normalize(feature.relation)}::${normalize(feature.target)}`
    ));
    const observedKeys = new Set(uniqueObserved.map((feature) =>
      `${normalize(feature.relation)}::${normalize(feature.target)}`
    ));
    const matchedFeatures = uniqueObserved.filter((feature) =>
      modelKeys.has(`${normalize(feature.relation)}::${normalize(feature.target)}`)
    );
    const missingFeatures = uniqueModel.filter((feature) =>
      !observedKeys.has(`${normalize(feature.relation)}::${normalize(feature.target)}`)
    );
    const precision = matchedFeatures.length / uniqueObserved.length;
    const recall = matchedFeatures.length / Math.max(1, uniqueModel.length);
    const score = precision + recall > 0
      ? (2 * precision * recall) / (precision + recall)
      : 0;
    if (matchedFeatures.length > 0) {
      results.push({ object, score, matchedFeatures, missingFeatures });
    }
  }
  return results.sort((a, b) => b.score - a.score).slice(0, Math.max(1, topK));
}

/** Evidence-dependent synaptic plasticity with diminishing returns. */
export function reinforceRelationWithEvidence(
  synapse: Synapse,
  params: {
    relation: string;
    experienceId: string;
    confidence?: number;
    learningRate?: number;
    evidenceText?: string;
    evidenceSource?: EvidenceSource;
  }
): { updated: boolean; evidenceCount: number; delta: number } {
  const durableEvidence = synapse.knowledgeEvidence ?? [];
  const priorEvidence = durableEvidence.filter((entry) =>
    entry.relationType === params.relation && entry.evidenceSource === "user" &&
    entry.sourceExperienceId !== params.experienceId
  );
  const alreadySeen = durableEvidence.some((entry) =>
    entry.relationType === params.relation && entry.sourceExperienceId === params.experienceId
  );
  const evidenceCount = new Set(priorEvidence.map((entry) => entry.sourceExperienceId)).size;
  const excerpt = params.evidenceText?.trim().slice(0, 200) ?? "";

  // Model-generated or unverified text can never enter the factual knowledge store.
  if (params.evidenceSource !== "user" || !excerpt) {
    return { updated: false, evidenceCount, delta: 0 };
  }
  if (alreadySeen) return { updated: false, evidenceCount, delta: 0 };

  const confidence = Math.max(0, Math.min(1, params.confidence ?? 0.5));
  const learningRate = Math.max(0, Math.min(0.25, params.learningRate ?? 0.12));
  const delta = learningRate * confidence / Math.sqrt(evidenceCount + 1);
  const before = synapse.weight;
  const after = Math.min(2, Math.max(-2, before + delta));
  recordSynapseChange(
    synapse, before, after,
    `explicit_relation:${params.relation.slice(0, 80)}`,
    30,
    {
      relationType: params.relation,
      confidence,
      sourceExperienceId: params.experienceId,
      evidenceText: excerpt,
      evidenceSource: "user",
      originType: "explicit_relation",
      actor: "learning_engine",
    }
  );
  synapse.knowledgeEvidence ??= [];
  synapse.knowledgeEvidence.push({
    relationType: params.relation.slice(0, 80),
    confidence,
    sourceExperienceId: params.experienceId,
    evidenceText: excerpt,
    evidenceSource: "user",
    timestamp: new Date().toISOString(),
  });
  if (synapse.knowledgeEvidence.length > 500) {
    synapse.knowledgeEvidence.splice(0, synapse.knowledgeEvidence.length - 500);
  }
  synapse.uses += 1;
  return { updated: true, evidenceCount: evidenceCount + 1, delta: after - before };
}

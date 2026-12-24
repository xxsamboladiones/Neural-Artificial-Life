import {
  queryKnowledgeFacts,
  recognizeWithEvidence,
  previewStructuralEvolution,
  type KnowledgePattern,
  type PerceptualFeature,
  normalizeEvidenceTerm,
} from "./neural-core/evidence-cognition.js";
import {
  LearningEngine,
  projectKnowledgeGraph,
  recognizeObjectByFeatures,
  type ObjectFeature,
  DEFAULT_NETWORK_CONFIG,
  ensureAssociativeSynapse,
  ensureConceptNeuron,
  findNeuronByLabel,
  predictAssociatedConcepts,
  runExperimentStep,
  type BrainState,
  type ExperimentInput,
  type ExperimentResult,
  type NetworkConfig,
  type Neuron,
  type PropagationSignal,
  type PropagationTrace,
  type Synapse,
} from "./neural-core/index.js";

/**
 * Fachada principal do Neural Brain v0.3.
 * Delega todos os cálculos matemáticos, plasticidade e aprendizado autônomo
 * para o núcleo modular `neural-core/`.
 */
export class NeuralBrain {
  readonly engine: LearningEngine;

  constructor(initial: Partial<BrainState> = {}) {
    this.engine = new LearningEngine(initial);
  }

  get state(): BrainState {
    return this.engine.state;
  }

  ensureNeuron(label: string): Neuron {
    const res = ensureConceptNeuron(this.state.neurons, label, {
      maxNeurons: this.state.config.maxNeurons,
      maxSynapses: this.state.config.maxSynapses,
      defaultActivation: this.state.config.defaultActivation,
    });
    if (!res.neuron) {
      throw new Error(
        `Limite de neurônios (${this.state.config.maxNeurons}) atingido ou rótulo inválido.`
      );
    }
    return res.neuron;
  }

  learn(
    input: string,
    concepts: string[],
    relations?: Array<{ source: string; relation: string; target: string; evidenceText?: string; evidenceSource?: "user" | "assistant" | "external" | "unverified" }>
  ) {
    return this.engine.processExperience(input, concepts, relations);
  }

  activate(seedLabels: string[], depth = 2, explicitRelationsOnly = false): Neuron[] {
    return this.engine.activateByLabels(seedLabels, depth, explicitRelationsOnly).activated;
  }

  activateWithSignals(
    seedLabels: string[],
    depth = 2,
    explicitRelationsOnly = false
  ): { activated: Neuron[]; signals: PropagationSignal[]; traces: PropagationTrace[] } {
    return this.engine.activateByLabels(seedLabels, depth, explicitRelationsOnly);
  }

  predictAssociations(cueConcepts: string[], topK = 5, explicitRelationsOnly = false) {
    return predictAssociatedConcepts(
      this.state.neurons,
      this.state.synapses,
      cueConcepts,
      topK,
      explicitRelationsOnly
    );
  }

  /** Projeção da memória relacional em átomos e links tipados. */
  knowledgeGraph() {
    return projectKnowledgeGraph(this.state.neurons, this.state.synapses, this.state.experiences);
  }

  private getRelationEvidenceInputs(): ReadonlyMap<string, string> {
    return new Map(this.state.experiences.map((experience) => [experience.id, experience.input]));
  }

  /** Recupera apenas relações com trecho literal verificável na experiência original. */
  relationsForSubjects(subjectLabels: string[]) {
    return subjectLabels.flatMap((subject) =>
      this.queryKnowledge({ subject }, 5000).map((fact) => ({
        subject: fact.subject,
        relation: fact.relation,
        object: fact.object,
        evidenceCount: fact.evidenceCount,
        confidence: fact.confidence,
        weight: fact.weight,
      }))
    );
  }

  /** Interseção de relações com proveniência literal; coocorrência não é evidência. */
  sharedRelations(subjectLabels: string[]) {
    const subjects = [...new Set(subjectLabels.map(normalizeEvidenceTerm).filter(Boolean))];
    if (subjects.length < 2) return [];
    const factsBySubject = subjects.map((subject) =>
      this.queryKnowledge({ subject }, 5000)
    );
    const canonicalRelation = (value: string) =>
      normalizeEvidenceTerm(value).replace(/^(possui|apresenta|contem) /, "tem ");
    const first = factsBySubject[0];
    const shared = first.filter((fact) => {
      const key = `${canonicalRelation(fact.relation)}::${normalizeEvidenceTerm(fact.object)}`;
      return factsBySubject.slice(1).every((facts) => facts.some((candidate) =>
        `${canonicalRelation(candidate.relation)}::${normalizeEvidenceTerm(candidate.object)}` === key
      ));
    });
    return shared.map((fact) => {
      const key = `${canonicalRelation(fact.relation)}::${normalizeEvidenceTerm(fact.object)}`;
      const matching = factsBySubject.slice(1).map((facts) => facts.find((candidate) =>
        `${canonicalRelation(candidate.relation)}::${normalizeEvidenceTerm(candidate.object)}` === key
      )!).filter(Boolean);
      const evidence = [fact, ...matching];
      return {
        subjects: evidence.map((item) => item.subject),
        relation: fact.relation,
        object: fact.object,
        evidenceCount: evidence.reduce((sum, item) => sum + item.evidenceCount, 0),
        confidence: evidence.reduce((sum, item) => sum + item.confidence, 0) / evidence.length,
        weight: evidence.reduce((sum, item) => sum + item.weight, 0) / evidence.length,
      };
    }).sort((a, b) => b.confidence - a.confidence || b.weight - a.weight);
  }

  /** Consulta padrões de fatos tipados com proveniência verificável. */
  queryKnowledge(pattern: KnowledgePattern = {}, limit = 100) {
    return queryKnowledgeFacts(
      this.state.neurons, this.state.synapses, this.state.experiences, pattern, limit
    );
  }

  /** Reconhecimento por evidências de canais independentes, sem inferir fatos ausentes. */
  recognizeFromEvidence(features: PerceptualFeature[], options: { topK?: number; minScore?: number } = {}) {
    return recognizeWithEvidence(
      this.state.neurons, this.state.synapses, this.state.experiences, features, options
    );
  }

  /** Prévia de poda/regeneração estrutural; nunca modifica a rede. */
  previewStructuralEvolution(options: {
    maxWeight?: number; maxUses?: number; minCoOccurrences?: number;
    minAgeDays?: number; protectImportance?: number;
  } = {}) {
    return previewStructuralEvolution(
      this.state.neurons, this.state.synapses, this.state.experiences, options
    );
  }

  /** Reconhece um objeto por correspondência de características e relações aprendidas. */
  recognizeObject(features: ObjectFeature[], topK = 5) {
    return recognizeObjectByFeatures(
      this.state.neurons,
      this.state.synapses,
      features,
      topK
    );
  }

  applyDecay() {
    return this.engine.applyDecayAndPrune(
      this.state.config.decayRate,
      0.005
    );
  }

  updateConfig(partial: Partial<NetworkConfig>): NetworkConfig {
    this.state.config = {
      ...DEFAULT_NETWORK_CONFIG,
      ...this.state.config,
      ...partial,
    };
    return this.state.config;
  }

  getNeuronById(id: string): Neuron | undefined {
    return this.state.neurons.find((n) => n.id === id);
  }

  getNeuronByLabel(label: string): Neuron | undefined {
    return findNeuronByLabel(this.state.neurons, label);
  }

  connectNeurons(
    sourceId: string,
    targetId: string,
    weight = 0.25
  ): { synapse: Synapse; created: boolean } {
    const src = this.getNeuronById(sourceId);
    const dst = this.getNeuronById(targetId);
    if (!src || !dst) {
      throw new Error("Neurônio de origem ou destino não encontrado.");
    }
    if (src.id === dst.id) {
      throw new Error("Não é possível conectar um neurônio a ele mesmo.");
    }
    const res = ensureAssociativeSynapse(this.state.synapses, src, dst, {
      maxSynapses: this.state.config.maxSynapses,
      initialWeight: weight,
    });
    if (!res.synapse) {
      throw new Error(
        `Limite de sinapses (${this.state.config.maxSynapses}) atingido.`
      );
    }
    if (!res.created && Number.isFinite(weight)) {
      res.synapse.weight = weight;
      res.synapse.updated_at = new Date().toISOString();
    }
    return { synapse: res.synapse, created: res.created };
  }

  runExperiment(input: ExperimentInput): ExperimentResult {
    return runExperimentStep(input);
  }

  stats() {
    const neurons = this.state.neurons;
    const synapses = this.state.synapses;
    const active = neurons.filter((n) => n.activation > 0.05).length;
    const avgWeight = synapses.length
      ? synapses.reduce((sum, s) => sum + s.weight, 0) / synapses.length
      : 0;
    const avgBias = neurons.length
      ? neurons.reduce((sum, n) => sum + n.bias, 0) / neurons.length
      : 0;
    const avgActivation = neurons.length
      ? neurons.reduce((sum, n) => sum + n.activation, 0) / neurons.length
      : 0;
    const currentLoss = this.state.lossHistory[0]?.loss ?? null;
    const associativeMetrics = this.engine.getAssociativeMetrics();

    return {
      neurons: neurons.length,
      synapses: synapses.length,
      experiences: this.state.experiences.length,
      active,
      averageWeight: Number(avgWeight.toFixed(4)),
      averageBias: Number(avgBias.toFixed(4)),
      averageActivation: Number(avgActivation.toFixed(4)),
      learningRate: this.state.config.learningRate,
      currentLoss:
        currentLoss !== null ? Number(currentLoss.toFixed(6)) : null,
      associativeRecallRate: Number(associativeMetrics.recallRate.toFixed(4)),
      associativeMetrics,
    };
  }
}

import type { Experience } from "./learning-engine.js";

export interface DiscoveryOptions {
  holdoutRatio?: number;
  minAntecedentCount?: number;
  minJointCount?: number;
  minTestAntecedentCount?: number;
  minLift?: number;
  maxCandidates?: number;
}

export interface DiscoveredRule {
  id: string;
  relationType: "co_occurrence_rule";
  antecedents: [string, string];
  consequent: string;
  train: {
    antecedentCount: number;
    jointCount: number;
    consequentCount: number;
    confidence: number;
    baselineRate: number;
    lift: number;
    surpriseBits: number;
  };
  temporalTest: {
    antecedentCount: number;
    truePositive: number;
    falsePositive: number;
    precision: number;
    consequentRate: number;
    lift: number | null;
    status: "supported" | "contradicted" | "insufficient";
  };
  discoveryScore: number;
  interpretation: string;
}

export interface DiscoveryReport {
  generatedAt: string;
  method: "temporal_holdout_pair_to_concept_mining";
  totalExperiences: number;
  trainingExperiences: number;
  testExperiences: number;
  candidateCount: number;
  supportedCount: number;
  contradictedCount: number;
  insufficientCount: number;
  status: "ok" | "insufficient_data";
  limitations: string[];
  candidates: DiscoveredRule[];
}

function normalizeConcept(value: string): string {
  return value.trim().toLocaleLowerCase("pt-BR").replace(/\s+/g, " ");
}

function transactionsOf(experiences: Experience[]) {
  return experiences.map((experience, index) => {
    const concepts = new Map<string, string>();
    for (const raw of experience.concepts ?? []) {
      const key = normalizeConcept(raw);
      if (key && !concepts.has(key)) concepts.set(key, raw.trim());
    }
    const parsedDate = Date.parse(experience.created_at);
    return {
      id: experience.id || String(index),
      date: Number.isFinite(parsedDate) ? parsedDate : index,
      concepts,
    };
  }).sort((a, b) => a.date - b.date);
}

function pairKey(a: string, b: string): string {
  return JSON.stringify(a < b ? [a, b] : [b, a]);
}

/**
 * Descobre regras observacionais A+B -> C em coocorrências históricas.
 * As regras são hipóteses, não causalidade. A validação usa experiências futuras
 * que não participaram da mineração dos candidatos.
 */
export function discoverConceptRules(
  experiences: Experience[],
  options: DiscoveryOptions = {}
): DiscoveryReport {
  const holdoutRatio = Math.min(0.5, Math.max(0.1, options.holdoutRatio ?? 0.3));
  const minAntecedentCount = Math.max(2, Math.floor(options.minAntecedentCount ?? 3));
  const minJointCount = Math.max(2, Math.floor(options.minJointCount ?? 2));
  const minTestAntecedentCount = Math.max(1, Math.floor(options.minTestAntecedentCount ?? 2));
  const minLift = Math.max(1, options.minLift ?? 1.15);
  const maxCandidates = Math.min(200, Math.max(1, Math.floor(options.maxCandidates ?? 40)));
  const transactions = transactionsOf(experiences);
  const splitAt = Math.max(2, Math.min(
    transactions.length - 1,
    Math.floor(transactions.length * (1 - holdoutRatio))
  ));
  const train = transactions.slice(0, splitAt);
  const test = transactions.slice(splitAt);
  const insufficient = transactions.length < 6 || test.length < 2;

  const antecedentCounts = new Map<string, number>();
  const consequentCounts = new Map<string, number>();
  const jointCounts = new Map<string, number>();
  const display = new Map<string, string>();

  for (const tx of train) {
    const keys = [...tx.concepts.keys()].sort();
    for (const key of keys) display.set(key, tx.concepts.get(key)!);
    for (const key of keys) consequentCounts.set(key, (consequentCounts.get(key) ?? 0) + 1);
    for (let i = 0; i < keys.length; i++) {
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i], b = keys[j];
        const pKey = pairKey(a, b);
        antecedentCounts.set(pKey, (antecedentCounts.get(pKey) ?? 0) + 1);
        for (const c of keys) {
          if (c === a || c === b) continue;
          const key = JSON.stringify([pKey, c]);
          jointCounts.set(key, (jointCounts.get(key) ?? 0) + 1);
        }
      }
    }
  }

  const testAntecedentCounts = new Map<string, number>();
  const testJointCounts = new Map<string, number>();
  const testConsequentCounts = new Map<string, number>();
  for (const tx of test) {
    const keys = [...tx.concepts.keys()].sort();
    for (const key of keys) {
      testConsequentCounts.set(key, (testConsequentCounts.get(key) ?? 0) + 1);
    }
    for (let i = 0; i < keys.length; i++) {
      for (let j = i + 1; j < keys.length; j++) {
        const pKey = pairKey(keys[i], keys[j]);
        testAntecedentCounts.set(pKey, (testAntecedentCounts.get(pKey) ?? 0) + 1);
        for (const c of keys) {
          if (c === keys[i] || c === keys[j]) continue;
          const key = JSON.stringify([pKey, c]);
          testJointCounts.set(key, (testJointCounts.get(key) ?? 0) + 1);
        }
      }
    }
  }

  const rules: DiscoveredRule[] = [];
  for (const [jointKey, jointCount] of jointCounts) {
      const [pKey, c] = JSON.parse(jointKey) as [string, string];
      const antecedentCount = antecedentCounts.get(pKey) ?? 0;
      if (antecedentCount < minAntecedentCount || jointCount < minJointCount) continue;
      const [a, b] = JSON.parse(pKey) as [string, string];
      const consequentCount = consequentCounts.get(c) ?? 0;
      const confidence = jointCount / antecedentCount;
      const baselineRate = consequentCount / train.length;
      const lift = baselineRate > 0 ? confidence / baselineRate : 0;
      if (lift < minLift) continue;

      const testAntecedentCount = testAntecedentCounts.get(pKey) ?? 0;
      const truePositive = testJointCounts.get(jointKey) ?? 0;
      const consequentTestCount = testConsequentCounts.get(c) ?? 0;
      const falsePositive = testAntecedentCount - truePositive;
      const precision = testAntecedentCount ? truePositive / testAntecedentCount : 0;
      const consequentRate = test.length ? consequentTestCount / test.length : 0;
      const testLift = consequentRate > 0 && testAntecedentCount >= minTestAntecedentCount
        ? precision / consequentRate
        : null;
      const status = testLift === null
        ? "insufficient"
        : testLift >= minLift ? "supported" : "contradicted";
      const surpriseBits = Math.log2(Math.max(1, lift));
      const discoveryScore = surpriseBits * Math.sqrt(jointCount) * (testLift === null ? 0.5 : Math.min(testLift, 3));

      rules.push({
        id: "rule:" + Buffer.from(JSON.stringify([a, b, c])).toString("base64url"),
        relationType: "co_occurrence_rule",
        antecedents: [display.get(a) ?? a, display.get(b) ?? b],
        consequent: display.get(c) ?? c,
        train: {
          antecedentCount, jointCount, consequentCount,
          confidence, baselineRate, lift, surpriseBits,
        },
        temporalTest: {
          antecedentCount: testAntecedentCount,
          truePositive,
          falsePositive,
          precision,
          consequentRate,
          lift: testLift,
          status,
        },
        discoveryScore,
        interpretation: "Associação observacional descoberta nos dados; não demonstra causalidade.",
      });
  }

  rules.sort((a, b) =>
    Number(b.temporalTest.status === "supported") - Number(a.temporalTest.status === "supported") ||
    b.discoveryScore - a.discoveryScore
  );
  const candidates = rules.slice(0, maxCandidates);
  const supportedCount = candidates.filter((r) => r.temporalTest.status === "supported").length;
  const contradictedCount = candidates.filter((r) => r.temporalTest.status === "contradicted").length;
  const insufficientCount = candidates.filter((r) => r.temporalTest.status === "insufficient").length;

  return {
    generatedAt: new Date().toISOString(),
    method: "temporal_holdout_pair_to_concept_mining",
    totalExperiences: transactions.length,
    trainingExperiences: train.length,
    testExperiences: test.length,
    candidateCount: candidates.length,
    supportedCount,
    contradictedCount,
    insufficientCount,
    status: insufficient ? "insufficient_data" : "ok",
    limitations: [
      "Descobre coocorrências entre conceitos já extraídos; não cria conceitos semânticos novos.",
      "Relações são observacionais, não causais.",
      "O teste temporal reduz vazamento, mas conjuntos pequenos produzem estimativas instáveis.",
      "Experiências repetidas ou dados enviesados podem gerar associações espúrias.",
      "Nenhuma hipótese é inserida automaticamente na rede.",
    ],
    candidates,
  };
}

/** Dataset sintético determinístico para experimentar o minerador sem contaminar a memória real. */
export function createDiscoveryDemoDataset(): Experience[] {
  const rows: string[][] = [];
  const add = (count: number, concepts: string[]) => {
    for (let i = 0; i < count; i++) rows.push(concepts);
  };
  add(6, ["jazz", "piano", "improvisação"]);
  add(2, ["jazz", "piano", "manhã"]);
  add(1, ["clássico", "piano", "improvisação"]);
  add(5, ["clássico", "piano", "partitura"]);
  add(4, ["jazz", "piano", "improvisação"]);
  add(1, ["jazz", "piano", "manhã"]);
  add(1, ["clássico", "piano", "improvisação"]);
  add(4, ["clássico", "piano", "partitura"]);
  return rows.map((concepts, index) => ({
    id: "demo-" + index,
    input: "[dataset sintético de demonstração]",
    concepts,
    created_at: new Date(Date.UTC(2026, 0, index + 1)).toISOString(),
  }));
}

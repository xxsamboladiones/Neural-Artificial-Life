import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { discoverConceptRules } from "../src/core/neural-core/discovery-lab.js";
import type { Experience } from "../src/core/neural-core/learning-engine.js";

function makeExperience(id: number, concepts: string[]): Experience {
  return {
    id: String(id),
    input: concepts.join(" "),
    concepts,
    created_at: new Date(Date.UTC(2026, 0, id + 1)).toISOString(),
  };
}

describe("Discovery Lab: mineração de hipóteses com teste temporal", () => {
  it("descobre uma associação surpreendente e testa em experiências futuras", () => {
    const data: Experience[] = [];
    let id = 0;
    const add = (count: number, concepts: string[]) => {
      for (let i = 0; i < count; i++) data.push(makeExperience(id++, concepts));
    };
    add(4, ["a", "b", "c"]);
    add(2, ["a", "b", "d"]);
    add(1, ["x", "y", "c"]);
    add(5, ["x", "y", "d"]);
    add(3, ["a", "b", "c"]);
    add(1, ["a", "b", "d"]);
    add(1, ["x", "y", "c"]);
    add(3, ["x", "y", "d"]);

    const report = discoverConceptRules(data, {
      holdoutRatio: 0.4,
      minAntecedentCount: 2,
      minJointCount: 2,
      minTestAntecedentCount: 2,
      minLift: 1.1,
    });
    const candidate = report.candidates.find((r) =>
      r.antecedents.includes("a") &&
      r.antecedents.includes("b") &&
      r.consequent === "c"
    );
    assert.ok(candidate, "deve encontrar a regra A+B -> C");
    assert.ok(candidate.train.lift > 1.1);
    assert.equal(candidate.temporalTest.status, "supported");
    assert.ok(candidate.temporalTest.lift! > 1.1);
    assert.equal(report.status, "ok");
  });

  it("não declara causalidade e sinaliza dados insuficientes", () => {
    const report = discoverConceptRules([
      makeExperience(0, ["sol", "estrela"]),
      makeExperience(1, ["sol", "luz"]),
      makeExperience(2, ["sol", "estrela"]),
    ]);
    assert.equal(report.status, "insufficient_data");
    assert.ok(report.limitations.some((item) => item.includes("causais")));
  });

  it("não inventa regras quando não há padrões com suporte suficiente", () => {
    const data = Array.from({ length: 12 }, (_, i) =>
      makeExperience(i, ["conceito-" + i, "outro-" + i])
    );
    const report = discoverConceptRules(data);
    assert.equal(report.candidateCount, 0);
  });
});

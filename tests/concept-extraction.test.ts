import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  fallbackConceptsFromText,
  fallbackRelationsFromText,
  groundConceptsInText,
  groundEntityCandidates,
} from "../server/ollama.js";

describe("Concept extraction grounding", () => {
  it("rejects concepts copied from a prompt example when absent from the current input", () => {
    const input = "Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, Urano e Netuno.";
    assert.deepEqual(groundConceptsInText(input, ["cachorro", "gato"]), []);
  });

  it("keeps grounded concepts despite accent differences", () => {
    assert.deepEqual(groundConceptsInText("O que é música?", ["musica"]), ["musica"]);
  });

  it("rejects mixed-script fragments and full propositions as concept labels", () => {
    const answer = "O Sol é, na verdade, uma estrela. Ele é composto por hidrogênio e hélio.";
    assert.deepEqual(
      groundConceptsInText(answer, [
        "Sol",
        "estrela",
        "hidrogênio",
        "gás巨星",
        "O Sol é uma estrela",
      ]),
      ["Sol", "estrela", "hidrogênio"],
    );
  });

  it("falls back to words from a short definitional question", () => {
    assert.deepEqual(fallbackConceptsFromText("O que é música?"), ["música"]);
  });

  it("recovers the explicit items from a list when the model output is unrelated", () => {
    assert.deepEqual(
      fallbackConceptsFromText("Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, Urano e Netuno."),
      ["Mercúrio", "Vênus", "Terra", "Marte", "Júpiter", "Saturno", "Urano", "Netuno"],
    );
  });

  it("removes Portuguese question words from the lexical fallback", () => {
    assert.deepEqual(
      fallbackConceptsFromText("Quais são os planetas do sistema solar?"),
      ["planetas", "sistema", "solar"],
    );
  });

  it("rejects comparison verbs even when they literally appear in the question", () => {
    assert.deepEqual(
      groundEntityCandidates("O que diferencia uma estrela de um planeta?", ["diferencia", "estrela", "planeta"]),
      ["estrela", "planeta"],
    );
  });

  it("keeps only the compared entities in a difference question fallback", () => {
    assert.deepEqual(
      fallbackConceptsFromText("O que diferencia uma estrela de um planeta?"),
      ["estrela", "planeta"],
    );
  });

  it("extracts the words in a short technical title without importing unrelated concepts", () => {
    assert.deepEqual(
      fallbackConceptsFromText("Conexões Neurais"),
      ["Conexões", "Neurais"],
    );
  });

  it("recovers a simple explicit definition relation when the model extractor returns nothing", () => {
    assert.deepEqual(
      fallbackRelationsFromText("O Sol é uma estrela."),
      [{
        source: "Sol",
        relation: "é um tipo de",
        target: "estrela",
        evidenceText: "O Sol é uma estrela.",
      }],
    );
  });

  it("does not turn questions into factual relations", () => {
    assert.deepEqual(fallbackRelationsFromText("O que é o Sol?"), []);
  });

  it("extracts simple definitions without a leading article", () => {
    assert.deepEqual(
      fallbackRelationsFromText("Sol é uma estrela."),
      [{
        source: "Sol",
        relation: "é um tipo de",
        target: "estrela",
        evidenceText: "Sol é uma estrela.",
      }],
    );
  });

  it("recovers simple possession relations from literal declarative text", () => {
    assert.deepEqual(
      fallbackRelationsFromText("A Terra possui atmosfera."),
      [{
        source: "Terra",
        relation: "possui",
        target: "atmosfera",
        evidenceText: "A Terra possui atmosfera.",
      }],
    );
  });
});

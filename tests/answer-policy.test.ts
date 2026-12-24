import assert from "node:assert/strict";
import test from "node:test";
import { buildGroundedKnowledgeReply, isKnowledgeQuestion } from "../server/answer-policy.js";

test("detects definitional questions as memory-grounded queries", () => {
  assert.equal(isKnowledgeQuestion("O que é o Sol?"), true);
  assert.equal(isKnowledgeQuestion("Quem foi Ada Lovelace?"), true);
  assert.equal(isKnowledgeQuestion("O Sol é um planeta?"), true);
  assert.equal(isKnowledgeQuestion("Como funciona uma lâmpada?"), true);
  assert.equal(isKnowledgeQuestion("Como você está?"), false);
  assert.equal(isKnowledgeQuestion("Você gosta de música?"), false);
});

test("does not fabricate an answer when the factual graph has no evidence", () => {
  const reply = buildGroundedKnowledgeReply(["Sol"], []);
  assert.match(reply, /Ainda não aprendi fatos verificáveis sobre Sol/);
});

test("answers only with facts retrieved from the factual graph", () => {
  const reply = buildGroundedKnowledgeReply(["Sol"], [
    { subject: "Sol", relation: "é um tipo de", object: "estrela" },
  ]);
  assert.match(reply, /Sol — é um tipo de → estrela/);
  assert.doesNotMatch(reply, /Terra|galáxia|gás quente/);
});

test("deduplicates repeated facts while preserving multiple subjects in shared facts", () => {
  const reply = buildGroundedKnowledgeReply(["Terra", "Marte"], [
    { subjects: ["Terra", "Marte"], relation: "tem", object: "atmosfera" },
    { subjects: ["Terra", "Marte"], relation: "tem", object: "atmosfera" },
  ]);
  assert.equal((reply.match(/atmosfera/g) ?? []).length, 1);
  assert.match(reply, /Terra \+ Marte/);
});

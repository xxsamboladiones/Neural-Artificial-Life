import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import Database from "better-sqlite3";
import { NeuralBrain } from "../src/core/brain.js";
import { BrainStore } from "../server/store.js";
import { buildPromptContext, retrieveEpisodicContext } from "../server/context-retrieval.js";

describe("Persistência SQLite, Versionamento e Migração", () => {
  it("persiste e recupera neurônios, sinapses, gradientes, perdas, avaliações e configurações", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nb-persist-"));
    const dbPath = path.join(tmpDir, "test.sqlite");

    const store1 = new BrainStore(dbPath);
    assert.equal(store1.getSchemaVersion(), 5);

    const brain1 = new NeuralBrain(store1.loadState());
    brain1.updateConfig({ learningRate: 0.25, defaultActivation: "relu" });
    brain1.learn("Sintetizadores criam timbres eletrônicos", [
      "sintetizadores",
      "timbres",
      "eletrônicos",
    ]);
    brain1.learn("Sintetizadores criam timbres eletrônicos", [
      "sintetizadores",
      "timbres",
      "eletrônicos",
    ]);

    // Este teste verifica a persistência do histórico, não pressupõe que
    // a aprendizagem associativa candidata produza uma loss supervisionada.
    brain1.state.lossHistory.push({
      timestamp: new Date().toISOString(),
      loss: 0.125,
      source: "persistence-fixture",
      epoch: 1,
    });

    const n = brain1.getNeuronByLabel("sintetizadores")!;
    n.bias = -0.35;
    store1.saveState(brain1.state);
    store1.close();

    // Reabre em nova instância simulando reinicialização
    const store2 = new BrainStore(dbPath);
    const loaded = store2.loadState();
    const brain2 = new NeuralBrain(loaded);

    assert.equal(brain2.state.neurons.length, 3);
    assert.ok(brain2.state.synapses.length >= 6);
    assert.equal(brain2.state.config.learningRate, 0.25);
    assert.equal(brain2.state.config.defaultActivation, "relu");
    assert.equal(brain2.getNeuronByLabel("sintetizadores")?.bias, -0.35);
    assert.ok(brain2.state.lossHistory.length > 0);
    assert.ok(brain2.state.evaluations.length > 0);

    store2.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it("cria backup automático antes de migrar banco v1 para o esquema atual v5", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nb-migrate-"));
    const dbPath = path.join(tmpDir, "legacy.sqlite");

    // Cria banco no formato v1
    const legacy = new Database(dbPath);
    legacy.exec(`
      CREATE TABLE neurons (id TEXT PRIMARY KEY, label TEXT NOT NULL, kind TEXT NOT NULL, bias REAL NOT NULL, activation REAL NOT NULL, created_at TEXT NOT NULL, last_active TEXT NOT NULL);
      CREATE TABLE synapses (id TEXT PRIMARY KEY, source_id TEXT NOT NULL, target_id TEXT NOT NULL, weight REAL NOT NULL, uses INTEGER NOT NULL, updated_at TEXT NOT NULL, UNIQUE(source_id,target_id));
      CREATE TABLE experiences (id TEXT PRIMARY KEY, input TEXT NOT NULL, concepts TEXT NOT NULL, created_at TEXT NOT NULL);
      INSERT INTO neurons VALUES ('n1', 'teste', 'concept', 0.1, 0.5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
    `);
    legacy.close();

    const store = new BrainStore(dbPath);
    assert.equal(store.getSchemaVersion(), 5);

    const files = fs.readdirSync(tmpDir);
    const hasBackup = files.some((f) => f.startsWith("legacy.sqlite.bak-v1-"));
    assert.equal(hasBackup, true, "Backup pré-migração não foi criado.");

    const state = store.loadState();
    assert.equal(state.neurons.length, 1);
    assert.equal(state.neurons[0].label, "teste");
    assert.equal(state.neurons[0].bias, 0.1);

    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });
});

describe("Memória episódica e recuperação contextual", () => {
  it("persiste mensagens, evita duplicação por requestId e recupera histórico após reabrir o SQLite", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nb-episodic-"));
    const dbPath = path.join(tmpDir, "chat.sqlite");
    const store = new BrainStore(dbPath);
    const conversation = store.createConversation("Estudo do Sol");
    const user = store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      content: "Estou estudando o funcionamento do Sol.",
      concepts: ["Sol", "evolução estelar"],
      requestId: "req-1",
    });
    store.appendMessage({
      conversationId: conversation.id,
      role: "assistant",
      content: "O Sol é uma estrela.",
      requestId: "req-1",
    });
    const duplicate = store.appendMessage({
      conversationId: conversation.id,
      role: "user",
      content: "Estou estudando o funcionamento do Sol.",
      requestId: "req-1",
    });
    assert.equal(duplicate.id, user.id);
    assert.equal(store.getConversationMessages(conversation.id).length, 2);
    store.close();

    const reopened = new BrainStore(dbPath);
    const messages = reopened.getConversationMessages(conversation.id);
    assert.equal(messages.length, 2);
    assert.deepEqual(messages.map((m) => m.role), ["user", "assistant"]);

    const nextConversation = reopened.createConversation("Pergunta de continuidade");
    const followUp = "Quanto tempo de vida ele ainda tem?";
    const result = retrieveEpisodicContext(reopened, {
      conversationId: nextConversation.id,
      query: followUp,
      queryConcepts: [],
    });
    assert.equal(result.continuityDetected, true);
    assert.ok(result.crossConversationEpisodes.some((ep) => ep.id === user.id));
    assert.ok(buildPromptContext({
      episodic: result,
      activatedNeurons: [{ label: "Sol", activation: 0.8 }],
      predictedAssociations: [{ label: "evolução estelar", activation: 0.5 }],
    }).includes("MEMÓRIA NEURAL ASSOCIATIVA — NÃO É CITAÇÃO LITERAL"));

    reopened.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });
});
